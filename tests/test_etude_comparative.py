import numpy as np
import pytest

from smartparking.etude_comparative import (
    BASE, add_noise, apply_filter, describe, letterbox, mcnemar_p, preprocess, region_mask, variants,
)
from smartparking.features import extract_single_features


def _crop(seed=0):
    return np.random.default_rng(seed).integers(0, 256, (96, 96, 3), dtype=np.uint8)


def test_reference_matches_project_features():
    img = _crop()
    ours = describe(preprocess(img, BASE, 35.0, 50.0), BASE)
    np.testing.assert_allclose(ours, extract_single_features(img, "hog_lbp"), rtol=1e-6, atol=1e-6)


def test_each_variant_changes_one_choice_and_runs():
    names = [v.name for v in variants()]
    assert len(names) == len(set(names))
    for v in variants():
        vec = describe(preprocess(_crop(1), v, 35.0, 50.0), v)
        assert vec.ndim == 1 and np.all(np.isfinite(vec))


@pytest.mark.parametrize("name", ["aucun", "gaussien3", "median5", "sharpening", "unsharp", "egalisation"])
def test_filters_keep_shape_and_dtype(name):
    gray = _crop()[:, :, 0]
    out = apply_filter(gray, name)
    assert out.shape == gray.shape and out.dtype == np.uint8


def test_letterbox_keeps_ratio():
    out = letterbox(_crop(), 30.0, 60.0, 96)
    assert out.shape == (96, 96, 3)
    assert out[:, :20].max() == 0 and out[:, -20:].max() == 0


def test_masks_and_noise():
    assert region_mask(96, "ellipse")[0, 0] == 0 and region_mask(96, "losange")[48, 48] == 255
    imgs = np.stack([_crop(i) for i in range(3)])
    assert add_noise(imgs, "poivre_sel_5pc", 1).shape == imgs.shape


def test_mcnemar():
    y = np.array([0, 1] * 50)
    assert mcnemar_p(y, y, y) == 1.0
    worse = y.copy(); worse[:30] = 1 - worse[:30]
    assert mcnemar_p(y, y, worse) < 0.001
