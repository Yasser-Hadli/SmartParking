from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Literal, Sequence

import cv2
import numpy as np

from smartparking.features import FeatureMode, extract_features, feature_dim

SplitName = Literal["train", "valid", "test"]

DEFAULT_MANIFEST_PATH = Path("data/experiment_v1/manifest.csv")


@dataclass(frozen=True)
class ManifestRow:
    """Ligne du manifeste expérimental (ordre et provenance préservés)."""

    index: int
    filepath: Path
    label: int
    split: str
    capture_date: str
    source_image_id: str
    annotation_id: str


def load_manifest(
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    split: SplitName | None = None,
) -> list[ManifestRow]:
    """Charge le manifeste sans chemin absolu et filtre optionnellement par split."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifeste introuvable : {path}")

    rows: list[ManifestRow] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, raw in enumerate(reader):
            row_split = (raw.get("split") or "").strip()
            if split is not None and row_split != split:
                continue
            rel_path = (raw.get("filepath") or "").strip()
            resolved_path = (path.parent / rel_path).resolve()
            label_raw = raw.get("label")
            if label_raw is None:
                raise ValueError(f"Colonne 'label' manquante à la ligne {idx}.")
            rows.append(
                ManifestRow(
                    index=idx,
                    filepath=resolved_path,
                    label=int(label_raw),
                    split=row_split,
                    capture_date=(raw.get("capture_date") or "").strip(),
                    source_image_id=(raw.get("source_image_id") or "").strip(),
                    annotation_id=(raw.get("annotation_id") or "").strip(),
                )
            )
    return rows


def decode_crop_bgr(image_path: Path | str) -> np.ndarray:
    """Décode une vignette JPEG en tableau NumPy BGR uint8 (96, 96, 3)."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image introuvable : {path}")
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Impossible de décoder l'image : {path}")
    return img


def iter_batches(
    rows: Sequence[ManifestRow],
    batch_size: int = 512,
) -> Iterator[tuple[list[ManifestRow], list[np.ndarray]]]:
    """Itère sur les lignes du manifeste par lots de vignettes décodées."""
    if batch_size <= 0:
        raise ValueError("batch_size doit être strictement positif.")

    for start in range(0, len(rows), batch_size):
        chunk = list(rows[start : start + batch_size])
        images = [decode_crop_bgr(row.filepath) for row in chunk]
        yield chunk, images


def build_split_features(
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    split: SplitName = "train",
    mode: FeatureMode = "hog_lbp",
    batch_size: int = 512,
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Extrait (X, y, indices) pour un split donné sans mélange ni fuite."""
    rows = load_manifest(manifest_path=manifest_path, split=split)
    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError("max_samples doit être strictement positif.")
        rows = rows[:max_samples]

    dim = feature_dim(mode)
    if not rows:
        return (
            np.empty((0, dim), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            [],
        )

    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    indices: list[int] = []

    for chunk, images in iter_batches(rows, batch_size=batch_size):
        x_batch = extract_features(images, mode=mode)
        y_batch = np.asarray([row.label for row in chunk], dtype=np.int64)
        x_chunks.append(x_batch)
        y_chunks.append(y_batch)
        indices.extend(row.index for row in chunk)

    X = np.vstack(x_chunks).astype(np.float32, copy=False)
    y = np.concatenate(y_chunks, axis=0).astype(np.int64, copy=False)
    return X, y, indices


def summarize_splits(
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
) -> dict[str, int]:
    """Compte le nombre de lignes par split dans le manifeste."""
    counts = {"train": 0, "valid": 0, "test": 0}
    for split_name in ("train", "valid", "test"):
        counts[split_name] = len(load_manifest(manifest_path, split=split_name))
    return counts


def iter_splits(
    splits: Iterable[SplitName] = ("train", "valid", "test"),
) -> Iterator[SplitName]:
    """Retourne l'ordre canonique des splits."""
    for s in splits:
        yield s