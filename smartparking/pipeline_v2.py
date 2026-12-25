"""Pipeline v2 (amélioré) : masque elliptique, seuil choisi sur Validation, recalage affine.

La v1 du polycope (features.py, classifier.py, demo_fixed.py, demo_predict.py, models/) n'est
ni modifiée ni remplacée : la v2 vit entièrement ici et dans models/v2/.

1. Descripteurs : la vignette 96x96 (contrat inchangé) passe en niveaux de gris, puis un masque
   elliptique centré (rayons 47, 47) supprime les 4 coins où débordent les voitures voisines.
   HOG (8x8, 2x2, 9 orientations, L2-Hys, transform_sqrt) est calculé sur l'image masquée ; LBP
   uniforme (P=8, R=1, 10 bins) n'est compté qu'à l'intérieur du masque. 4366 dimensions.
   C'est exactement la variante « masque ellipse » de smartparking/etude_comparative.py.
2. Classifieur : StandardScaler + LinearSVC ajustés sur Train ; C puis le seuil de
   decision_function choisis sur Validation (F1 macro) ; pipeline gelé (SHA-256) dans
   models/v2/ AVANT toute lecture de Test ; Test évalué une seule fois.
3. Cadrage : ORB n'utilise que les zones statiques (les 100 régions de places, élargies de
   roi_margin_px, sont exclues), puis la dérive estimée est corrigée par warpAffine avant
   extract_spots. Aucune annotation COCO n'est lue à l'inférence.

Exemples :
    python -m smartparking.pipeline_v2 --train-v2
    python -m smartparking.pipeline_v2 --demo-v2 artifacts/demo_v2
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import cv2
import joblib
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupKFold

from smartparking import features as F
from smartparking.classifier import (
    SEED, check_no_leakage, check_split, fit_logged, load_pipeline, make_pipeline, metrics, plot_confusion, sha256,
    versions,
)
from smartparking.feature_dataset import DEFAULT_MANIFEST_PATH, build_split_features, decode_crop_bgr, load_manifest
from smartparking.localization import SpotCrop, attach_predictions, extract_spots, load_config

ROOT = Path(__file__).resolve().parents[1]
MODELS_V2 = Path("models/v2")
FIGURES_V2 = Path("docs/figures/v2")
V1_INFO = Path("models/model_info.json")

C_GRID_V2: tuple[float, ...] = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
THRESHOLD_GRID: tuple[float, ...] = tuple(float(t) for t in np.round(np.arange(-0.60, 0.60 + 1e-9, 0.05), 2))
FEATURE_DIM_V2 = 4366

# Contrôle de cadrage v2 (seuils fixés avant tout essai sur les images de démonstration)
ORB_FEATURES = 4000
RATIO_TEST = 0.7
MIN_GOOD = 30
MIN_INLIERS = 30
MIN_INLIER_RATIO = 0.35
MAX_RESIDUAL_PX = 2.0
MAX_CORNER_SHIFT_PX = 12.0
RANSAC_SEED = 12345


# ============================================================== 1. descripteurs v2
def ellipse_mask(size: int = 96) -> np.ndarray:
    """Masque elliptique centré (rayons size/2 - 1) ; identique à etude_comparative.region_mask."""
    mask = np.zeros((size, size), dtype=np.uint8)
    c = size // 2
    cv2.ellipse(mask, (c, c), (c - 1, c - 1), 0, 0, 360, 255, -1)
    return mask


ELLIPSE_MASK = ellipse_mask(96)
_INSIDE = ELLIPSE_MASK > 0


def extract_single_features_v2(image_bgr: np.ndarray) -> np.ndarray:
    gray = F.to_grayscale_uint8(image_bgr)  # valide le contrat (96, 96, 3) BGR uint8
    masked = cv2.bitwise_and(gray, gray, mask=ELLIPSE_MASK)
    h = hog(masked, orientations=F.HOG_ORIENTATIONS, pixels_per_cell=F.HOG_PIXELS_PER_CELL,
            cells_per_block=F.HOG_CELLS_PER_BLOCK, block_norm=F.HOG_BLOCK_NORM,
            transform_sqrt=F.HOG_TRANSFORM_SQRT, feature_vector=True)
    codes = local_binary_pattern(masked, P=F.LBP_P, R=F.LBP_R, method=F.LBP_METHOD)[_INSIDE]
    hist, _ = np.histogram(codes, bins=F.LBP_BINS, range=(0, F.LBP_BINS))
    hist = hist.astype(np.float32) / max(float(hist.sum()), 1.0)
    vec = np.concatenate([np.asarray(h, dtype=np.float32), hist]).astype(np.float32)
    if not np.all(np.isfinite(vec)):
        raise ValueError("Valeurs non finies dans les descripteurs v2.")
    return vec


def extract_features_v2(images_bgr: Sequence[np.ndarray]) -> np.ndarray:
    """Matrice (N, 4366) float32 finie ; chaque image doit respecter (96, 96, 3) BGR uint8."""
    rows = [extract_single_features_v2(img) for img in images_bgr]
    if not rows:
        return np.empty((0, FEATURE_DIM_V2), dtype=np.float32)
    return np.vstack(rows).astype(np.float32, copy=False)


def _extract_rows(paths: list[Path]) -> np.ndarray:
    return extract_features_v2([decode_crop_bgr(p) for p in paths])


def build_split_features_v2(manifest: Path | str, split: str, n_jobs: int = -1, chunk: int = 500):
    """(X, y, indices, dates) d'un split, dans l'ordre du manifeste."""
    rows = load_manifest(manifest, split=split)
    chunks = [rows[i:i + chunk] for i in range(0, len(rows), chunk)]
    parts = joblib.Parallel(n_jobs=n_jobs)(joblib.delayed(_extract_rows)([r.filepath for r in c]) for c in chunks)
    X = np.vstack(parts).astype(np.float32, copy=False) if parts else np.empty((0, FEATURE_DIM_V2), np.float32)
    y = np.array([r.label for r in rows], dtype=np.int64)
    return X, y, [r.index for r in rows], np.array([r.capture_date for r in rows])


# ============================================================== 2. classifieur à seuil
def _check_X(pipeline, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"X doit être 2D (N, D), reçu ndim={X.ndim}.")
    if X.shape[1] != int(pipeline.n_features_in_):
        raise ValueError(f"Dimension attendue {int(pipeline.n_features_in_)}, reçu {X.shape[1]}.")
    if not np.issubdtype(X.dtype, np.number) or not np.all(np.isfinite(X)):
        raise ValueError("X contient des valeurs non numériques ou non finies (NaN/Inf).")
    return X.astype(np.float32, copy=False)


def decision_v2(pipeline, X: np.ndarray) -> np.ndarray:
    return np.asarray(pipeline.decision_function(_check_X(pipeline, X)), dtype=np.float64).ravel()


def predict_v2(pipeline, X: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """(classes int64 0/1, scores) : occupée (1) si decision_function > threshold."""
    scores = decision_v2(pipeline, X)
    return (scores > threshold).astype(np.int64), scores


def select_threshold(scores: np.ndarray, y: np.ndarray, grid: Sequence[float] = THRESHOLD_GRID):
    """Seuil de F1 macro maximale sur Validation ; à égalité, le plus proche de 0 (défaut SVM)."""
    rows = [dict(seuil=float(t), **metrics(y, (scores > t).astype(np.int64))) for t in grid]
    best = sorted(rows, key=lambda r: (-r["f1_macro"], -r["accuracy"], abs(r["seuil"])))[0]
    return best, rows


def mcnemar_exact(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, Any]:
    from scipy.stats import binomtest
    a_ok, b_ok = pred_a == y, pred_b == y
    n01, n10 = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    p = 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)
    return dict(v1_juste_v2_faux=n01, v1_faux_v2_juste=n10, p_value=p)


def select_on_validation_v2(manifest: Path) -> dict[str, Any]:
    """Train / Validation uniquement : ne lit jamais Test."""
    leakage = check_no_leakage(manifest)
    t0 = time.perf_counter()
    X_tr, y_tr, i_tr, g_tr = build_split_features_v2(manifest, "train")
    X_va, y_va, i_va, _ = build_split_features_v2(manifest, "valid")
    extraction_s = time.perf_counter() - t0
    check_split(X_tr, y_tr, i_tr, "train/v2", FEATURE_DIM_V2)
    check_split(X_va, y_va, i_va, "valid/v2", FEATURE_DIM_V2)
    print(f"Descripteurs v2 : train {X_tr.shape}, valid {X_va.shape} ({extraction_s:.0f} s)", flush=True)
    baseline = metrics(y_va, DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr).predict(X_va))

    grid, models = [], {}
    for c in C_GRID_V2:
        pipe = make_pipeline(c)
        log = fit_logged(pipe, X_tr, y_tr)
        pred, _ = predict_v2(pipe, X_va, 0.0)
        grid.append(dict(C=c, **log, valid_seuil_0=metrics(y_va, pred)))
        models[c] = pipe
        m = grid[-1]["valid_seuil_0"]
        print(f"v2 C={c:<8g} acc={m['accuracy']*100:6.2f} f1m={m['f1_macro']*100:6.2f} iter={log['n_iter']} "
              f"conv={log['converge']}", flush=True)
    best = sorted(grid, key=lambda r: (-r["valid_seuil_0"]["f1_macro"], -r["valid_seuil_0"]["accuracy"], r["C"]))[0]
    C = best["C"]
    scores_va = decision_v2(models[C], X_va)
    seuil, seuils = select_threshold(scores_va, y_va)
    t = seuil["seuil"]
    print(f"v2 : C={C:g} ; seuil={t:+.2f} -> acc={seuil['accuracy']*100:.2f} f1m={seuil['f1_macro']*100:.2f} "
          f"P1={seuil['precision_1']*100:.2f} R1={seuil['recall_1']*100:.2f}", flush=True)

    # Comparaison v1 / v2 sur Validation (modèle v1 gelé, rechargé en lecture seule)
    v1_info = json.loads(V1_INFO.read_text(encoding="utf-8"))
    v1 = load_pipeline(v1_info["chemin_pipeline"])
    X_va1, y_va1, i_va1 = build_split_features(manifest, split="valid", mode=v1_info["mode"])
    assert i_va1 == i_va and np.array_equal(y_va1, y_va)
    pred_v1 = np.asarray(v1.predict(X_va1), dtype=np.int64)
    pred_v2 = (scores_va > t).astype(np.int64)
    comparaison = dict(v1=metrics(y_va, pred_v1), v2=metrics(y_va, pred_v2), mcnemar=mcnemar_exact(y_va, pred_v1, pred_v2))

    # Stabilité : GroupKFold(5) par date sur Train, pipeline complet + seuil retenu dans chaque pli
    folds = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X_tr, y_tr, g_tr)):
        pipe = make_pipeline(C)
        log = fit_logged(pipe, X_tr[tr], y_tr[tr])
        m = metrics(y_tr[te], predict_v2(pipe, X_tr[te], t)[0])
        folds.append(dict(pli=k, n_train=int(len(tr)), n_test=int(len(te)), dates_test=int(len(set(g_tr[te]))),
                          accuracy=m["accuracy"], f1_macro=m["f1_macro"], converge=log["converge"]))
    accs, f1s = [f["accuracy"] for f in folds], [f["f1_macro"] for f in folds]
    cv = dict(n_splits=5, groupes="capture_date", seuil=t, accuracy_moyenne=float(np.mean(accs)),
              accuracy_ecart_type=float(np.std(accs)), f1_macro_moyenne=float(np.mean(f1s)),
              f1_macro_ecart_type=float(np.std(f1s)), plis=folds)
    print(f"GroupKFold v2 : acc {cv['accuracy_moyenne']*100:.2f} ± {cv['accuracy_ecart_type']*100:.2f}", flush=True)
    return dict(leakage=leakage, baseline_valid=baseline, grille_C=grid, C=C,
                C_en_borne=C in (C_GRID_V2[0], C_GRID_V2[-1]), seuil=seuil, grille_seuils=seuils,
                seuil_en_borne=t in (THRESHOLD_GRID[0], THRESHOLD_GRID[-1]), comparaison_valid=comparaison,
                cv_train_groupkfold=cv, extraction_s=extraction_s, scores_valid=scores_va, data=(X_tr, y_tr, X_va))


def train_v2(manifest: Path | str = DEFAULT_MANIFEST_PATH, models_dir: Path | str = MODELS_V2,
             figures_dir: Path | str = FIGURES_V2, evaluate_test: bool = True) -> dict[str, Any]:
    """Sélection sur Validation, gel dans models/v2/, puis (option) évaluation unique sur Test."""
    manifest, models_dir, figures_dir = Path(manifest), Path(models_dir), Path(figures_dir)
    pipe_path, info_path = models_dir / "svm_pipeline.joblib", models_dir / "model_info.json"
    if models_dir.resolve() == Path("models").resolve():
        raise ValueError("La v2 ne doit pas écraser le modèle v1 : utilisez models/v2/.")
    if info_path.exists():
        raise RuntimeError(f"{info_path} existe déjà : la v2 est gelée, refus de la réentraîner.")
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    sel = select_on_validation_v2(manifest)
    X_tr, y_tr, X_va = sel.pop("data")
    scores_va = sel.pop("scores_valid")
    frozen = make_pipeline(sel["C"])
    log = fit_logged(frozen, X_tr, y_tr)
    if not np.allclose(decision_v2(frozen, X_va), scores_va, atol=1e-9):
        raise RuntimeError("Le pipeline gelé ne reproduit pas les scores de sélection.")
    joblib.dump(frozen, pipe_path)
    info = dict(
        version="v2", description="HOG+LBP sur vignette 96x96 masquee par une ellipse (47, 47) ; "
                                  "occupee si decision_function > seuil",
        feature_dim=FEATURE_DIM_V2, C=sel["C"], threshold=sel["seuil"]["seuil"], seed=SEED,
        date_gel=datetime.now(timezone.utc).isoformat(timespec="seconds"), versions=versions(),
        c_grid=list(C_GRID_V2), C_en_borne=sel["C_en_borne"], threshold_grid=list(THRESHOLD_GRID),
        seuil_en_borne=sel["seuil_en_borne"],
        regle_selection="C : F1 macro Validation max au seuil 0 (puis accuracy, puis C le plus petit) ; "
                        "seuil : F1 macro Validation max (puis accuracy, puis |seuil| le plus petit)",
        convergence=dict(n_iter=log["n_iter"], convergence_warning=log["convergence_warning"],
                         converge=log["converge"]),
        entrainement_s=log["fit_s"], extraction_train_valid_s=sel["extraction_s"], controle_fuite=sel["leakage"],
        baseline_valid=sel["baseline_valid"],
        validation=dict(meilleur=sel["seuil"], grille_C=sel["grille_C"], grille_seuils=sel["grille_seuils"],
                        comparaison_v1_v2=sel["comparaison_valid"]),
        cv_train_groupkfold=sel["cv_train_groupkfold"],
        cadrage=dict(orb_features=ORB_FEATURES, ratio_test=RATIO_TEST, min_good=MIN_GOOD, min_inliers=MIN_INLIERS,
                     min_inlier_ratio=MIN_INLIER_RATIO, max_residual_px=MAX_RESIDUAL_PX,
                     max_corner_shift_px=MAX_CORNER_SHIFT_PX, masque_statique="100 regions exclues, marge 3 px"),
        chemin_pipeline=pipe_path.as_posix(), pipeline_sha256=sha256(pipe_path),
        pipeline_octets=pipe_path.stat().st_size,
    )
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Gel v2 : C={info['C']:g} seuil={info['threshold']:+.2f} -> {pipe_path} "
          f"(SHA-256 {info['pipeline_sha256'][:12]}...)", flush=True)
    if evaluate_test:
        info = evaluate_v2_on_test(manifest, models_dir, figures_dir)
    return info


def evaluate_v2_on_test(manifest: Path | str = DEFAULT_MANIFEST_PATH, models_dir: Path | str = MODELS_V2,
                        figures_dir: Path | str = FIGURES_V2) -> dict[str, Any]:
    """Lecture UNIQUE de Test par le pipeline v2 gelé, rechargé depuis le disque."""
    manifest, models_dir, figures_dir = Path(manifest), Path(models_dir), Path(figures_dir)
    info_path = models_dir / "model_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if "test" in info:
        raise RuntimeError("Test déjà évalué pour la v2 gelée : refus d'une seconde évaluation.")
    pipe_path = Path(info["chemin_pipeline"])
    if sha256(pipe_path) != info["pipeline_sha256"]:
        raise RuntimeError("Le pipeline v2 sur disque ne correspond pas au modèle gelé (SHA-256).")
    pipe = load_pipeline(pipe_path)
    X_te, y_te, i_te, _ = build_split_features_v2(manifest, "test")
    check_split(X_te, y_te, i_te, "test/v2", info["feature_dim"])
    predict_v2(pipe, X_te[:64], info["threshold"])  # chauffe
    t0 = time.perf_counter()
    pred, _ = predict_v2(pipe, X_te, info["threshold"])
    inf_s = time.perf_counter() - t0
    info["test"] = dict(metrics(y_te, pred), inference_total_s=inf_s, inference_ms_par_image=inf_s / len(X_te) * 1000,
                        date_evaluation=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    v1_test = json.loads(V1_INFO.read_text(encoding="utf-8")).get("test", {})
    info["comparaison_test_v1"] = {k: v1_test.get(k) for k in ("accuracy", "precision_1", "recall_1", "f1_0", "f1_1",
                                                               "f1_macro", "matrice_confusion", "FN", "FP")}
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion(info["test"]["matrice_confusion"], figures_dir / "matrice_confusion_test_v2.png",
                   f"Test v2 (evaluation unique) - ellipse, C={info['C']:g}, seuil={info['threshold']:+.2f}")
    t = info["test"]
    print(f"Test v2 : acc={t['accuracy']*100:.2f} f1m={t['f1_macro']*100:.2f} CM={t['matrice_confusion']} "
          f"(v1 : acc={v1_test.get('accuracy', float('nan'))*100:.2f} CM={v1_test.get('matrice_confusion')})",
          flush=True)
    return info


# ============================================================== 3. cadrage : masque statique + recalage
def _is_rectangle(region) -> bool:
    x1, y1, x2, y2 = region.bbox
    return set(region.polygon) == {(x1, y1), (x2 - 1, y1), (x2 - 1, y2 - 1), (x1, y2 - 1)}


def static_mask(config, roi_margin_px: int = 3) -> np.ndarray:
    """255 partout, 0 dans les régions des places élargies de roi_margin_px (zones où se garent les voitures)."""
    mask = np.full((config.height, config.width), 255, dtype=np.uint8)
    places = np.zeros_like(mask)
    for region in config.regions:
        if _is_rectangle(region):
            x1, y1, x2, y2 = region.bbox
            mask[max(0, y1 - roi_margin_px):min(config.height, y2 + roi_margin_px),
                 max(0, x1 - roi_margin_px):min(config.width, x2 + roi_margin_px)] = 0
        else:
            cv2.fillPoly(places, [np.array(region.polygon, np.int32)], 255)
    if places.any():
        k = 2 * roi_margin_px + 1
        mask[cv2.dilate(places, np.ones((k, k), np.uint8)) > 0] = 0
    return mask


def order_corners(points) -> np.ndarray:
    """4 sommets ordonnés haut-gauche, haut-droite, bas-droite, bas-gauche (float32)."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    by_y = pts[np.argsort(pts[:, 1], kind="stable")]
    top = by_y[:2][np.argsort(by_y[:2, 0], kind="stable")]
    bottom = by_y[2:][np.argsort(by_y[2:, 0], kind="stable")]
    return np.array([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)


CROP_DST = np.float32([[0, 0], [95, 0], [95, 95], [0, 95]])


def extract_spots_v2(image: np.ndarray, config) -> list:
    """Vignettes 96x96 : polygone à 4 sommets -> redressement de perspective ; rectangle -> découpe + resize (v1)."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Image BGR uint8 a trois canaux requise")
    if image.shape[:2] != (config.height, config.width):
        raise ValueError("Dimensions incompatibles avec la camera de reference")
    rect_regions = [r for r in config.regions if _is_rectangle(r)]
    by_id = {s.id: s for s in extract_spots(image, config)} if rect_regions else {}
    out = []
    for region in config.regions:
        if _is_rectangle(region):
            out.append(by_id[region.id])  # strictement le découpage v1
        elif len(region.polygon) == 4:
            M = cv2.getPerspectiveTransform(order_corners(region.polygon), CROP_DST)
            crop = cv2.warpPerspective(image, M, (96, 96), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            out.append(SpotCrop(region.id, crop, region.bbox))
        else:
            raise ValueError(f"{region.id} : seuls les polygones à 4 sommets sont redressés")
    return out


def check_and_align_view(reference: np.ndarray, frame: np.ndarray, config, roi_margin_px: int = 3):
    """Contrôle de cadrage sur les zones statiques, puis recalage de ``frame`` dans le repère de ``reference``.

    Retourne (image recalée, rapport). Lève ValueError si la vue est refusée.
    """
    for name, img in (("reference", reference), ("frame", frame)):
        if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Image {name} : BGR uint8 (H, W, 3) attendue")
    if frame.shape != reference.shape or reference.shape[:2] != (config.height, config.width):
        raise ValueError("Dimensions ou format incompatibles")
    mask = static_mask(config, roi_margin_px)
    detector = cv2.ORB_create(nfeatures=ORB_FEATURES)
    ka, da = detector.detectAndCompute(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), mask)
    kb, db = detector.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), mask)
    if da is None or db is None:
        raise ValueError("Cadrage non verifiable : points statiques insuffisants")
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO_TEST * p[1].distance]
    if len(good) < MIN_GOOD:
        raise ValueError(f"Cadrage non verifiable : correspondances statiques insuffisantes ({len(good)} < {MIN_GOOD})")
    source = np.float32([ka[m.queryIdx].pt for m in good])
    dest = np.float32([kb[m.trainIdx].pt for m in good])
    cv2.setRNGSeed(RANSAC_SEED)
    matrix, inl = cv2.estimateAffinePartial2D(source, dest, method=cv2.RANSAC, ransacReprojThreshold=2)
    if matrix is None or inl is None:
        raise ValueError("Cadrage non verifiable : recalage impossible")
    inside = inl.ravel().astype(bool)
    n = int(inside.sum())
    if n < MIN_INLIERS or n / len(good) < MIN_INLIER_RATIO:
        raise ValueError(f"Cadrage non verifiable : points statiques coherents insuffisants ({n} sur {len(good)})")
    errors = np.linalg.norm(source @ matrix[:, :2].T + matrix[:, 2] - dest, axis=1)
    h, w = reference.shape[:2]
    corners = np.float32([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
    max_shift = float(np.linalg.norm(corners @ matrix[:, :2].T + matrix[:, 2] - corners, axis=1).max())
    residual = float(np.median(errors[inside]))
    if max_shift > MAX_CORNER_SHIFT_PX or residual > MAX_RESIDUAL_PX:
        raise ValueError(f"Cadrage incompatible : deplacement estime {max_shift:.2f}px, residu {residual:.2f}px")
    # matrix envoie le repère de la référence vers celui de frame : WARP_INVERSE_MAP échantillonne
    # frame en M·(x, y) pour chaque pixel (x, y) de la référence, donc recale frame sur la référence.
    aligned = cv2.warpAffine(frame, matrix, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
    return aligned, dict(matches=len(good), inliers=n, median_residual_px=residual, max_corner_shift_px=max_shift,
                         recale=True, roi_margin_px=roi_margin_px, matrix=matrix.tolist())


# ============================================================== inférence complète v2
def load_v2(models_dir: Path | str = ROOT / MODELS_V2):
    """(pipeline, info) v2 après vérification de l'empreinte SHA-256."""
    models_dir = Path(models_dir)
    info = json.loads((models_dir / "model_info.json").read_text(encoding="utf-8"))
    pipe_path = models_dir / "svm_pipeline.joblib"
    if sha256(pipe_path) != info["pipeline_sha256"]:
        raise ValueError("Le pipeline v2 sur disque ne correspond pas à l'empreinte de model_info.json.")
    pipe = load_pipeline(pipe_path)
    if int(pipe.n_features_in_) != FEATURE_DIM_V2:
        raise ValueError("Dimension du pipeline v2 incohérente.")
    return pipe, info


def classify_frame_v2(reference: np.ndarray, image: np.ndarray, config, pipeline, threshold: float,
                      appliquer_check_view: bool = True) -> dict[str, Any]:
    """Cadrage + recalage, puis classification v2. Lève ValueError si la vue est refusée.

    appliquer_check_view=False (diagnostic explicite) : le contrôle est exécuté pour information ;
    en cas de refus, aucune correction n'est appliquée et l'image est analysée telle quelle.
    """
    if appliquer_check_view:
        aligned, check = check_and_align_view(reference, image, config)
    else:
        try:
            aligned, check = check_and_align_view(reference, image, config)
            check = dict(check, verdict_informatif="accepte")
        except ValueError as exc:
            aligned, check = image, dict(verdict_informatif="refuse", raison=str(exc), recale=False)
    spots = extract_spots_v2(aligned, config)
    t0 = time.perf_counter()
    X = extract_features_v2([s.image for s in spots])
    t1 = time.perf_counter()
    labels, scores = predict_v2(pipeline, X, threshold)
    t2 = time.perf_counter()
    assert len(labels) == len(spots), "une prédiction par place attendue"
    classified = attach_predictions(spots, {s.id: int(v) for s, v in zip(spots, labels)})
    libres = sum(1 for s in classified if s.label == 0)
    return dict(check=check, spots=classified, libres=libres, occupees=len(classified) - libres,
                total=len(classified), extraction_s=t1 - t0, svm_s=t2 - t1, aligned=aligned, threshold=threshold,
                scores={s.id: float(v) for s, v in zip(spots, scores)})


def run_demo_v2(output: Path, images: Sequence[Path] | None = None) -> dict[str, Any]:
    """v2 sur les images de démonstration, contrôle APPLIQUÉ ; comparaison place par place avec la v1."""
    from smartparking.demo_predict import classify_frame, render

    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Dossier de sortie non vide : {output}")
    for protected in (ROOT / "data", ROOT / "demo_images", ROOT / "models", ROOT / "configs"):
        if output == protected.resolve() or protected.resolve() in output.parents:
            raise ValueError("Sortie dans des données protégées")
    config = load_config(ROOT / "configs" / "parking_auto.json")
    read = lambda p: cv2.imdecode(np.frombuffer(Path(p).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    reference = read(ROOT / "demo_images" / config.reference_image)
    pipe2, info2 = load_v2()
    v1_info = json.loads((ROOT / V1_INFO).read_text(encoding="utf-8"))
    pipe1 = load_pipeline(ROOT / v1_info["chemin_pipeline"])
    images = list(images) if images else sorted((ROOT / "demo_images" / "train").glob("*.jpg"))
    output.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = dict(version="v2", C=info2["C"], threshold=info2["threshold"], check_view_applique=True,
                                  note="Aucune annotation COCO lue ; couleurs = predictions, pas verite terrain.",
                                  images=[])
    for path in images:
        image = read(path)
        entry: dict[str, Any] = dict(image=path.name)
        try:
            v1 = classify_frame(reference, image, config, pipe1, v1_info["mode"])
            entry["v1"] = dict(statut="acceptee", libres=v1["libres"], occupees=v1["occupees"])
            v1_labels = {s.id: s.label for s in v1["spots"]}
        except ValueError as exc:
            v1d = classify_frame(reference, image, config, pipe1, v1_info["mode"], appliquer_check_view=False)
            entry["v1"] = dict(statut="refusee", raison=str(exc), diagnostic_libres=v1d["libres"],
                               diagnostic_occupees=v1d["occupees"])
            v1_labels = {s.id: s.label for s in v1d["spots"]}
        try:
            res = classify_frame_v2(reference, image, config, pipe2, info2["threshold"])
        except ValueError as exc:
            entry["v2"] = dict(statut="refusee", raison=str(exc))
            report["images"].append(entry)
            print(f"{path.name[:19]} v2 REFUSEE : {exc}", flush=True)
            continue
        chk = {k: v for k, v in res["check"].items() if k != "matrix"}
        diff = sorted(k for k, s in ((s.id, s) for s in res["spots"]) if v1_labels.get(k) != s.label)
        entry["v2"] = dict(statut="acceptee", cadrage=chk, libres=res["libres"], occupees=res["occupees"],
                           total=res["total"], extraction_ms=res["extraction_s"] * 1000, svm_ms=res["svm_s"] * 1000,
                           places_differentes_de_v1=[dict(id=k, v1=v1_labels.get(k),
                                                          v2=next(s.label for s in res["spots"] if s.id == k),
                                                          score_v2=round(res["scores"][k], 3)) for k in diff],
                           scores={k: round(v, 3) for k, v in res["scores"].items()})
        modele = f"SVM lineaire v2 (masque ellipse), C={info2['C']:g}, seuil={info2['threshold']:+.2f}"
        out = render(res["aligned"], res["spots"], res, modele)
        cv2.imwrite(str(output / f"{path.stem.split('_jpg.rf.')[0]}_v2.png"), out)
        print(f"{path.name[:19]} v2 ACCEPTEE : {chk['inliers']}/{chk['matches']} points statiques, "
              f"derive {chk['max_corner_shift_px']:.2f}px -> libres {res['libres']} occupees {res['occupees']} ; "
              f"v1 {entry['v1']} ; {len(diff)} places differentes", flush=True)
        report["images"].append(entry)
    (output / "rapport_v2.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    ap.add_argument("--models", type=Path, default=MODELS_V2)
    ap.add_argument("--figures", type=Path, default=FIGURES_V2)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--train-v2", action="store_true", help="sélection Validation, gel, puis Test une seule fois")
    group.add_argument("--train-v2-sans-test", action="store_true", help="s'arrêter après le gel")
    group.add_argument("--test-v2-seulement", action="store_true", help="évaluer une seule fois la v2 déjà gelée")
    group.add_argument("--demo-v2", type=Path, metavar="SORTIE", help="v2 sur demo_images/train (contrôle appliqué)")
    args = ap.parse_args(argv)
    if args.demo_v2:
        run_demo_v2(args.demo_v2)
    elif args.test_v2_seulement:
        evaluate_v2_on_test(args.manifest, args.models, args.figures)
    else:
        train_v2(args.manifest, args.models, args.figures, evaluate_test=args.train_v2)


if __name__ == "__main__":
    main()
