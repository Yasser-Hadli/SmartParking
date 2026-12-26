"""Jeu de données V3 : géométrie XML, échelles, découpages, descripteurs, refus du Test, états absents."""
from pathlib import Path

import numpy as np
import pytest

from smartparking import dataset_v3 as D
from smartparking import features as F
from smartparking.localization import extract_spots


def test_places_are_exactly_p001_p100():
    places = D.load_places()
    assert [p.place_id for p in places] == [f"P{i:03d}" for i in range(1, 101)]
    assert len({p.xml_id for p in places}) == 100
    assert all(len(p.polygon_1280) == 4 for p in places)


@pytest.mark.parametrize("res", ["1280", "640"])
def test_configs_valid_in_both_resolutions(res):
    cfg = D.make_config(res)
    w, h = D.RESOLUTIONS[res]
    assert (cfg.width, cfg.height) == (w, h) and len(cfg.regions) == 100
    for r in cfg.regions:
        assert all(0 <= x < w and 0 <= y < h for x, y in r.polygon)


def test_640_scaling_matches_roboflow_factors():
    p = D.load_places()[0]
    a = np.asarray(D.scale_polygon(p.polygon_1280, "640"), float)
    b = np.asarray(p.polygon_1280, float) * [0.5, 640 / 720]
    assert np.abs(a - b).max() <= 0.5 + 1e-9


def test_bbox_crop_is_exactly_localization_extract_spots():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    cfg = D.make_config("1280")
    a = D.crop_regions(img, cfg, "bbox")
    b = [s.image for s in extract_spots(img, cfg)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    r = D.crop_regions(img, cfg, "redresse")
    assert len(r) == 100 and all(c.shape == (96, 96, 3) and c.dtype == np.uint8 for c in r)


def test_hog_and_lbp_are_columns_of_hog_lbp():
    rng = np.random.default_rng(1)
    crops = [rng.integers(0, 256, (96, 96, 3), dtype=np.uint8) for _ in range(4)]
    X = D.describe(crops, "plain")
    assert X.shape == (4, D.FEATURE_DIM) and X.dtype == np.float32
    assert np.array_equal(D.select_columns(X, "hog"), F.extract_features(crops, mode="hog"))
    assert np.array_equal(D.select_columns(X, "lbp"), F.extract_features(crops, mode="lbp"))
    assert D.describe(crops, "ellipse").shape == (4, D.FEATURE_DIM)


def test_resolution_change_keeps_size_contract():
    img = np.zeros((720, 1280, 3), np.uint8)
    assert D.to_resolution(img, "640").shape == (640, 640, 3)
    assert D.to_resolution(img, "1280") is img


def test_selections_never_contain_test_dates():
    from smartparking.pklot_raw import load_allowed_dates
    allowed, _ = load_allowed_dates()
    for split in ("train", "valid"):
        rows = D.load_selection(split)
        assert rows and all(allowed[r["date"]] == split for r in rows)
    with pytest.raises(ValueError):
        D.load_selection("test")


def test_index_files_ignores_unlisted_dates(tmp_path: Path):
    (tmp_path / "a").mkdir()
    for n in ("2012-09-11_15_16_58.jpg", "2012-09-18_10_00_00.jpg", "notes.jpg"):
        (tmp_path / "a" / n).write_bytes(b"x")
    idx = D.index_files(tmp_path, ".jpg", {"2012-09-11": "train"})
    assert list(idx) == ["2012-09-11_15_16_58"]


def test_missing_xml_state_stays_none(tmp_path: Path):
    places = D.load_places()[:2]
    xml = tmp_path / "x.xml"
    pts = "".join(f'<point x="{x}" y="{y}"/>' for x, y in places[0].polygon_1280)
    pts2 = "".join(f'<point x="{x}" y="{y}"/>' for x, y in places[1].polygon_1280)
    xml.write_text(f'<parking id="pucpr"><space id="{places[0].xml_id}" occupied="1"><contour>{pts}</contour></space>'
                   f'<space id="{places[1].xml_id}"><contour>{pts2}</contour></space></parking>', encoding="utf-8")
    assert D.xml_labels(xml, places) == [1, None]


def test_rows_cover_p001_p100():
    assert {D.row_of(f"P{i:03d}") for i in range(1, 101)} == {"R1", "R2", "R3", "R4", "R5"}
    with pytest.raises(ValueError):
        D.row_of("P101")
