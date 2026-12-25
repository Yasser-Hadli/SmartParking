from __future__ import annotations

from typing import Literal, Sequence

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

FeatureMode = Literal["hog", "lbp", "hog_lbp"]

EXPECTED_SHAPE = (96, 96, 3)

HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"
HOG_TRANSFORM_SQRT = True

LBP_P = 8
LBP_R = 1.0
LBP_METHOD = "uniform"
LBP_BINS = LBP_P + 2  # 10 bins


def validate_crop_bgr(image_bgr: np.ndarray) -> np.ndarray:
    """Vérifie qu'une vignette respecte le contrat (96, 96, 3) uint8 BGR."""
    if not isinstance(image_bgr, np.ndarray):
        raise TypeError("image_bgr doit être un tableau NumPy.")
    if image_bgr.ndim != 3 or image_bgr.shape != EXPECTED_SHAPE:
        raise ValueError(
            f"Forme attendue {EXPECTED_SHAPE}, reçu {image_bgr.shape}."
        )
    if image_bgr.dtype != np.uint8:
        raise ValueError(
            f"Type attendu uint8, reçu {image_bgr.dtype}."
        )
    return image_bgr


def to_grayscale_uint8(image_bgr: np.ndarray) -> np.ndarray:
    """Convertit une image BGR (96, 96, 3) uint8 en niveaux de gris uint8."""
    valid = validate_crop_bgr(image_bgr)
    gray = cv2.cvtColor(valid, cv2.COLOR_BGR2GRAY)
    return np.asarray(gray, dtype=np.uint8)


def extract_hog(image_bgr: np.ndarray) -> np.ndarray:
    """Extrait le vecteur HOG 1D (float32) pour une vignette 96x96 BGR."""
    gray = to_grayscale_uint8(image_bgr)
    vec = hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm=HOG_BLOCK_NORM,
        transform_sqrt=HOG_TRANSFORM_SQRT,
        feature_vector=True,
    )
    out = np.asarray(vec, dtype=np.float32).ravel()
    if not np.all(np.isfinite(out)):
        raise ValueError("Des valeurs non finies ont été détectées dans HOG.")
    return out


def extract_lbp(image_bgr: np.ndarray) -> np.ndarray:
    """Extrait l'histogramme LBP uniform normalisé 1D (float32, 10 bins)."""
    gray = to_grayscale_uint8(image_bgr)
    codes = local_binary_pattern(
        gray,
        P=LBP_P,
        R=LBP_R,
        method=LBP_METHOD,
    )
    hist, _ = np.histogram(
        codes.ravel(),
        bins=LBP_BINS,
        range=(0, LBP_BINS),
    )
    hist = hist.astype(np.float32, copy=False)
    total = float(hist.sum())
    if total > 0.0:
        hist /= total
    if not np.all(np.isfinite(hist)):
        raise ValueError("Des valeurs non finies ont été détectées dans LBP.")
    return hist


def extract_single_features(
    image_bgr: np.ndarray,
    mode: FeatureMode = "hog_lbp",
) -> np.ndarray:
    """Extrait le vecteur 1D selon le mode ('hog', 'lbp' ou 'hog_lbp')."""
    if mode == "hog":
        vec = extract_hog(image_bgr)
    elif mode == "lbp":
        vec = extract_lbp(image_bgr)
    elif mode == "hog_lbp":
        vec = np.concatenate(
            [extract_hog(image_bgr), extract_lbp(image_bgr)],
            axis=0,
        ).astype(np.float32, copy=False)
    else:
        raise ValueError(
            f"Mode inconnu '{mode}'. Choisir parmi: 'hog', 'lbp', 'hog_lbp'."
        )
    return np.asarray(vec, dtype=np.float32).ravel()


def extract_features(
    images_bgr: Sequence[np.ndarray],
    mode: FeatureMode = "hog_lbp",
) -> np.ndarray:
    """Extrait une matrice 2D (N, D) float32 pour un lot de vignettes BGR."""
    if mode not in ("hog", "lbp", "hog_lbp"):
        raise ValueError(
            f"Mode inconnu '{mode}'. Choisir parmi: 'hog', 'lbp', 'hog_lbp'."
        )

    rows = [extract_single_features(img, mode=mode) for img in images_bgr]
    if len(rows) == 0:
        dim = feature_dim(mode)
        return np.empty((0, dim), dtype=np.float32)

    matrix = np.vstack(rows).astype(np.float32, copy=False)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Des valeurs non finies ont été détectées dans la matrice.")
    return matrix


def feature_dim(mode: FeatureMode = "hog_lbp") -> int:
    """Retourne la dimension attendue D pour le mode choisi."""
    dummy = np.zeros(EXPECTED_SHAPE, dtype=np.uint8)
    return int(extract_single_features(dummy, mode=mode).shape[0])