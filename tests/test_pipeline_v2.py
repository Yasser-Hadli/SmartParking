"""Tests de la v2 : descripteurs à masque elliptique et contrôle de cadrage avec recalage affine."""
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from smartparking import etude_comparative as E
from smartparking.features import extract_features
from smartparking.localization import load_config
from smartparking.pipeline_v2 import (
    ELLIPSE_MASK, FEATURE_DIM_V2, MAX_CORNER_SHIFT_PX, THRESHOLD_GRID, check_and_align_view, extract_features_v2,
    predict_v2, select_threshold, static_mask,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config():
    return load_config(ROOT / "configs" / "parking_auto.json")


@pytest.fixture(scope="module")
def reference(config):
    path = ROOT / "demo_images" / config.reference_image
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)


def _crops(n=6, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (96, 96, 3), dtype=np.uint8) for _ in range(n)]


def test_extract_features_v2_shape_dtype_finite():
    X = extract_features_v2(_crops())
    assert X.shape == (6, FEATURE_DIM_V2) == (6, 4366) and X.dtype == np.float32 and np.all(np.isfinite(X))
    assert extract_features_v2([]).shape == (0, 4366)
    np.testing.assert_array_equal(X, extract_features_v2(_crops()))  # déterministe


def test_extract_features_v2_contract_and_mask():
    with pytest.raises((ValueError, TypeError)):
        extract_features_v2([np.zeros((64, 64, 3), np.uint8)])
    with pytest.raises((ValueError, TypeError)):
        extract_features_v2([np.zeros((96, 96, 3), np.float32)])
    assert ELLIPSE_MASK.shape == (96, 96) and ELLIPSE_MASK[48, 48] == 255
    assert ELLIPSE_MASK[0, 0] == ELLIPSE_MASK[0, 95] == ELLIPSE_MASK[95, 0] == ELLIPSE_MASK[95, 95] == 0
    a, b = _crops(1)[0], _crops(1)[0].copy()
    b[~(ELLIPSE_MASK > 0)] = 255 - b[~(ELLIPSE_MASK > 0)]  # ne change QUE les coins hors ellipse
    np.testing.assert_array_equal(extract_features_v2([a]), extract_features_v2([b]))
    assert not np.array_equal(extract_features(([a]))[:, :4356], extract_features([b])[:, :4356])  # la v1 y est sensible


def test_extract_features_v2_matches_comparative_study_ellipse_variant():
    v = replace(E.BASE, masque="ellipse")
    for img in _crops(3, seed=5):
        expected = E.describe(E.preprocess(img, v, 40.0, 60.0), v)
        np.testing.assert_allclose(extract_features_v2([img])[0], expected, rtol=0, atol=1e-6)


def test_predict_v2_threshold_and_validation():
    class Fake:
        n_features_in_ = 3
        def decision_function(self, X):
            return X[:, 0]
    X = np.array([[-0.2, 0, 0], [0.05, 0, 0], [0.5, 0, 0]], np.float32)
    labels, scores = predict_v2(Fake(), X, 0.1)
    assert labels.dtype == np.int64 and labels.tolist() == [0, 0, 1]
    assert predict_v2(Fake(), X, -0.3)[0].tolist() == [1, 1, 1]
    for bad in (X[:, :2], X[0], np.array([[np.nan, 0, 0]], np.float32)):
        with pytest.raises(ValueError):
            predict_v2(Fake(), bad, 0.0)
    assert THRESHOLD_GRID[0] == -0.6 and THRESHOLD_GRID[-1] == 0.6 and len(THRESHOLD_GRID) == 25 and 0.0 in THRESHOLD_GRID
    y = np.array([0, 0, 1, 1]); s = np.array([-1.0, -0.3, -0.2, 1.0])
    best, rows = select_threshold(s, y)
    assert best["f1_macro"] == 1.0 and -0.3 <= best["seuil"] < -0.2 and len(rows) == 25


def test_static_mask_excludes_parking_regions(config):
    mask = static_mask(config, roi_margin_px=3)
    assert mask.shape == (config.height, config.width) and mask.dtype == np.uint8
    for r in config.regions:
        x1, y1, x2, y2 = r.bbox
        assert not mask[y1:y2, x1:x2].any()
    assert (mask == 255).sum() > 0.5 * mask.size  # il reste des zones statiques


def _translate(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    h, w = img.shape[:2]
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def test_small_shift_is_accepted_and_realigned(reference, config):
    shifted = _translate(reference, 3, 0)
    aligned, info = check_and_align_view(reference, shifted, config)
    assert info["recale"] and info["inliers"] >= 30 and 2.0 <= info["max_corner_shift_px"] <= 4.0
    assert info["matrix"][0][2] == pytest.approx(3, abs=0.5) and abs(info["matrix"][1][2]) < 0.5
    inner = (slice(20, -20), slice(20, -20))
    err_before = np.abs(shifted[inner].astype(float) - reference[inner]).mean()
    err_after = np.abs(aligned[inner].astype(float) - reference[inner]).mean()
    assert aligned.shape == reference.shape and err_after < 0.25 * err_before


def test_identity_and_large_shift(reference, config):
    aligned, info = check_and_align_view(reference, reference.copy(), config)
    assert info["max_corner_shift_px"] < 0.5
    np.testing.assert_allclose(aligned.astype(float), reference.astype(float), atol=1)
    with pytest.raises(ValueError):
        check_and_align_view(reference, np.roll(reference, 25, axis=1), config)
    with pytest.raises(ValueError):
        check_and_align_view(reference, _translate(reference, 25, 0), config)
    assert MAX_CORNER_SHIFT_PX < 25
    with pytest.raises(ValueError):
        check_and_align_view(reference, reference[:320], config)


# ---------------------------------------------------------------- configuration v2 et redressement
from smartparking.localization import extract_spots
from smartparking.pipeline_v2 import extract_spots_v2, order_corners


def test_order_corners_tl_tr_br_bl():
    pts = [[108, 40], [100, 0], [88, 40], [120, 0]]  # parallélogramme incliné, ordre mélangé
    np.testing.assert_array_equal(order_corners(pts), np.float32([[100, 0], [120, 0], [108, 40], [88, 40]]))


def test_extract_spots_v2_rectangles_identical_to_v1(reference, config):
    a, b = extract_spots(reference, config), extract_spots_v2(reference, config)
    assert [s.id for s in a] == [s.id for s in b]
    assert all(np.array_equal(x.image, y.image) and x.bbox == y.bbox for x, y in zip(a, b))


def test_extract_spots_v2_rectifies_polygon():
    from smartparking.localization import parse_config
    img = np.zeros((100, 100, 3), np.uint8)
    quad = [[40, 10], [60, 10], [50, 90], [30, 90]]  # place inclinée
    cv2.fillPoly(img, [np.array(quad, np.int32)], (255, 255, 255))
    cfg = parse_config(dict(reference=dict(camera_id="t", image="x.jpg", width=100, height=100),
                            regions=[dict(id="P001", type="polygon", points=quad)]))
    (spot,) = extract_spots_v2(img, cfg)
    assert spot.image.shape == (96, 96, 3) and spot.image.dtype == np.uint8
    assert spot.image[3:-3, 3:-3].min() > 200  # la place redressée remplit la vignette, sans fond noir voisin


def test_parking_v2_config_rebuild_matches_file(reference):
    import json
    from smartparking.config_v2 import build_adjusted_config, polygon_iou_pairs
    from smartparking.localization import load_config as lc
    v1 = lc(ROOT / "configs" / "parking_auto.json")
    built, report = build_adjusted_config(reference, v1)
    on_disk = json.loads((ROOT / "configs" / "parking_v2_ajuste.json").read_text(encoding="utf-8"))
    assert built == on_disk  # reproductible depuis l'image de référence et la v1 seulement
    v2 = lc(ROOT / "configs" / "parking_v2_ajuste.json")
    assert len(polygon_iou_pairs(v1)) == 16 and polygon_iou_pairs(v2) == []


def test_parking_complet_config_rebuild_matches_file(reference):
    import json
    from smartparking.config_complet import build_complete_config
    from smartparking.localization import load_config as lc
    built, report = build_complete_config(reference, lc(ROOT / "configs" / "parking_auto.json"),
                                          lc(ROOT / "configs" / "parking_v2_ajuste.json"))
    on_disk = json.loads((ROOT / "configs" / "parking_complet.json").read_text(encoding="utf-8"))
    assert built == on_disk  # reproductible depuis l'image de référence et les configurations v1/v2
    assert report["total"] == len(on_disk["regions"]) == 100 + report["places_ajoutees"]

