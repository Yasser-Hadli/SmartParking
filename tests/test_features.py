from __future__ import annotations

import numpy as np
import pytest

from smartparking.feature_dataset import (
    DEFAULT_MANIFEST_PATH,
    build_split_features,
    load_manifest,
    summarize_splits,
)
from smartparking.features import (
    extract_features,
    extract_hog,
    extract_lbp,
    feature_dim,
)


def _make_dummy_crop(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)


def test_feature_dimensions_contract() -> None:
    assert feature_dim("hog") == 4356
    assert feature_dim("lbp") == 10
    assert feature_dim("hog_lbp") == 4366


def test_single_image_shapes_finite_and_deterministic() -> None:
    crop = _make_dummy_crop(seed=42)

    hog_1 = extract_hog(crop)
    hog_2 = extract_hog(crop)
    assert hog_1.shape == (4356,)
    assert hog_1.dtype == np.float32
    assert np.all(np.isfinite(hog_1))
    assert np.array_equal(hog_1, hog_2)

    lbp_1 = extract_lbp(crop)
    lbp_2 = extract_lbp(crop)
    assert lbp_1.shape == (10,)
    assert lbp_1.dtype == np.float32
    assert np.all(np.isfinite(lbp_1))
    assert np.isclose(float(lbp_1.sum()), 1.0, atol=1e-5)
    assert np.array_equal(lbp_1, lbp_2)


def test_batch_preserves_order_and_matches_modes() -> None:
    crops = [_make_dummy_crop(seed=i) for i in range(4)]

    x_hog = extract_features(crops, mode="hog")
    x_lbp = extract_features(crops, mode="lbp")
    x_both = extract_features(crops, mode="hog_lbp")

    assert x_hog.shape == (4, 4356)
    assert x_lbp.shape == (4, 10)
    assert x_both.shape == (4, 4366)
    assert x_both.dtype == np.float32
    assert np.allclose(x_both, np.hstack([x_hog, x_lbp]), atol=1e-6)


@pytest.mark.parametrize(
    "bad_crop",
    [
        np.zeros((64, 64, 3), dtype=np.uint8),
        np.zeros((96, 96), dtype=np.uint8),
        np.zeros((96, 96, 3), dtype=np.float32),
    ],
)
def test_rejects_incompatible_crop(bad_crop: np.ndarray) -> None:
    with pytest.raises((TypeError, ValueError)):
        extract_hog(bad_crop)
    with pytest.raises((TypeError, ValueError)):
        extract_lbp(bad_crop)


def test_manifest_splits_and_sample_extraction() -> None:
    counts = summarize_splits(DEFAULT_MANIFEST_PATH)
    assert counts == {"train": 12000, "valid": 3000, "test": 3000}

    for split in ("train", "valid", "test"):
        rows = load_manifest(DEFAULT_MANIFEST_PATH, split=split)
        assert len(rows) == counts[split]
        X, y, indices = build_split_features(
            manifest_path=DEFAULT_MANIFEST_PATH,
            split=split,
            mode="hog_lbp",
            batch_size=3,
            max_samples=6,
        )
        assert X.shape == (6, 4366)
        assert X.dtype == np.float32
        assert np.all(np.isfinite(X))
        assert y.shape == (6,)
        assert set(np.unique(y)).issubset({0, 1})
        assert indices == [r.index for r in rows[:6]]