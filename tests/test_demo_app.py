"""Tests sans fenêtre de smartparking.app_demo (aucune boucle graphique n'est lancée)."""
import base64
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from smartparking import app_demo
from smartparking.app_demo import (
    analyse, bgr_to_png_b64, decision_scores, display_name, fit_size, hover_text, list_demo_images, load_resources,
    outcome_report, overlay_preview, read_image, spot_at,
)
from smartparking.localization import ClassifiedSpot

ROOT = Path(__file__).resolve().parents[1]


def test_list_and_load_demo_images():
    paths = list_demo_images()
    assert len(paths) == 6 and paths == sorted(paths)
    assert all(p.suffix.lower() == ".jpg" and p.parent == ROOT / "demo_images" / "train" for p in paths)
    for p in paths:
        img = read_image(p)
        assert img.dtype == np.uint8 and img.shape == (640, 640, 3)
    assert display_name(paths[0]) == "12/09/2012  06:05:16"
    assert list_demo_images(ROOT / "dossier_inexistant") == []


def test_read_image_accented_path_and_invalid_file(tmp_path):
    folder = tmp_path / "données éàç"
    folder.mkdir()
    img = np.random.default_rng(0).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    (folder / "vignette é.png").write_bytes(buf.tobytes())
    np.testing.assert_array_equal(read_image(folder / "vignette é.png"), img)
    (folder / "faux.jpg").write_bytes(b"pas une image")
    with pytest.raises(ValueError):
        read_image(folder / "faux.jpg")


def test_bgr_to_png_b64_roundtrip():
    img = np.random.default_rng(1).integers(0, 256, (12, 17, 3), dtype=np.uint8)
    b64 = bgr_to_png_b64(img)
    raw = base64.b64decode(b64)
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), img)


@pytest.mark.parametrize("bad", [None, np.zeros((5, 5), np.uint8), np.zeros((5, 5, 3), np.float32),
                                 np.zeros((0, 5, 3), np.uint8), np.zeros((5, 5, 4), np.uint8)])
def test_bgr_to_png_b64_rejects_invalid(bad):
    with pytest.raises(ValueError):
        bgr_to_png_b64(bad)


def test_fit_size_keeps_ratio():
    assert fit_size(640, 750, 320, 1000) == (320, 375)
    assert fit_size(640, 640, 1000, 300) == (300, 300)
    assert fit_size(0, 10, 100, 100) == (0, 0)


def test_analyse_uses_real_pipeline_and_never_predicts_on_rejected_view():
    res = load_resources(ROOT)
    assert res.mode == "hog_lbp" and res.C == pytest.approx(1e-5)
    ok = analyse(res, res.reference.copy())
    assert ok.statut == "acceptee" and ok.has_predictions and ok.total == 100
    assert ok.libres + ok.occupees == 100 and set(ok.predictions.values()) <= {0, 1}
    assert ok.rendered.shape[1] == 640 and ok.rendered.shape[0] > 640  # bandeau de render() : enregistrement
    assert ok.preview.shape == res.reference.shape                      # aperçu GUI : même taille que l'original
    assert [s.id for s in ok.spots] == sorted(ok.predictions) and len(ok.spots) == 100
    shifted = np.roll(res.reference, 25, axis=1)
    rejected = analyse(res, shifted)  # check_view appliqué par défaut
    assert rejected.statut == "refusee" and not rejected.has_predictions
    assert rejected.rendered is None and rejected.libres is None and rejected.predictions == {}
    assert rejected.preview is None and rejected.spots == []
    diag = analyse(res, shifted, diagnostic=True)
    assert diag.statut == "diagnostic" and diag.check["verdict_informatif"] == "refuse"
    report = outcome_report(diag, None, res)
    assert report["check_view_applique"] is False and report["total"] == 100


def test_import_is_headless_and_without_pillow():
    code = ("import sys, tkinter; import smartparking.app_demo; "
            "print(tkinter._default_root is None, 'PIL' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.split()[-2:] == ["True", "False"]
    source = Path(app_demo.__file__).read_text(encoding="utf-8")
    assert "PIL" not in source and "ImageTk" not in source


def _spot(sid, bbox, label):
    return ClassifiedSpot(sid, np.zeros((96, 96, 3), np.uint8), bbox, label)


def test_overlay_preview_same_size_and_only_inside_boxes():
    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    spots = [_spot("P001", (20, 30, 50, 90), 0), _spot("P002", (100, 30, 130, 90), 1)]
    out = overlay_preview(img, spots)
    assert out.shape == img.shape and out.dtype == np.uint8
    outside = np.ones(img.shape[:2], bool)
    for s in spots:
        x1, y1, x2, y2 = s.bbox
        outside[max(0, y1 - 2):y2 + 2, max(0, x1 - 2):x2 + 2] = False
    np.testing.assert_array_equal(out[outside], img[outside])       # rien n'est dessiné hors des places
    assert not np.array_equal(out[40:80, 25:45], img[40:80, 25:45])  # remplissage semi-transparent
    diag = overlay_preview(img, spots, diagnostic=True)
    assert diag.shape == img.shape and not np.array_equal(diag[10:20, 10:40], img[10:20, 10:40])  # badge
    with pytest.raises(ValueError):
        overlay_preview(img.astype(np.float32), spots)


def test_spot_at_and_hover_text():
    a, b = _spot("P001", (0, 0, 20, 40), 0), _spot("P002", (15, 0, 35, 40), 1)
    assert spot_at([a, b], 5, 10) is a and spot_at([a, b], 30, 10) is b
    assert spot_at([a, b], 18, 20) is b       # chevauchement : la place la plus centrée
    assert spot_at([a, b], 50, 50) is None
    assert hover_text(b) == "Place P002  •  Prédite : OCCUPÉE (1)"
    assert hover_text(a, -1.234) == "Place P001  •  Prédite : LIBRE (0)  •  score SVM −1,23"


def test_decision_scores_agree_with_predictions():
    res = load_resources(ROOT)
    image = read_image(list_demo_images()[-1])  # 31/10/2012 : vue acceptée
    ok = analyse(res, image)
    scores = decision_scores(res, ok.spots)
    assert scores is not None and set(scores) == set(ok.predictions)
    assert all((scores[k] > 0) == (ok.predictions[k] == 1) for k in scores)
    flipped = [_spot(s.id, s.bbox, 1 - s.label) if i == 0 else s for i, s in enumerate(ok.spots)]
    flipped = [ClassifiedSpot(s.id, o.image, s.bbox, s.label) for s, o in zip(flipped, ok.spots)]
    assert decision_scores(res, flipped) is None  # incohérence -> aucun score affiché


V2_READY = (ROOT / "models" / "v2" / "model_info.json").is_file()


@pytest.mark.skipif(not V2_READY, reason="models/v2/ absent : lancer python -m smartparking.pipeline_v2 --train-v2")
def test_analyse_v2_realigns_and_uses_frozen_threshold():
    res = load_resources(ROOT)
    assert res.has_v2 and res.v2_error == ""
    ok = analyse(res, res.reference.copy(), version="v2")
    assert ok.statut == "acceptee" and ok.version == "v2" and ok.check["recale"] is True
    assert ok.threshold == res.threshold_v2 and len(ok.scores) == ok.total == 100
    assert all((ok.scores[k] > ok.threshold) == (ok.predictions[k] == 1) for k in ok.scores)
    assert ok.preview.shape == res.reference.shape and ok.rendered.shape[0] > res.reference.shape[0]
    rejected = analyse(res, np.roll(res.reference, 25, axis=1), version="v2")
    assert rejected.statut == "refusee" and not rejected.has_predictions and rejected.predictions == {}
    report = outcome_report(ok, None, res)
    assert report["pipeline"] == "v2" and report["seuil"] == res.threshold_v2
    spot = ok.spots[0]
    assert hover_text(spot, 0.4123, -0.1) .endswith("Score SVM : +0,41 (seuil −0,10)")


def test_missing_v2_keeps_v1_working(monkeypatch):
    def boom(*a, **k):
        raise ValueError("v2 corrompue")
    monkeypatch.setattr(app_demo, "load_v2", boom)
    res = load_resources(ROOT)
    assert not res.has_v2
    out = analyse(res, res.reference.copy(), version="v2")
    assert out.statut == "erreur" and not out.has_predictions
    assert analyse(res, res.reference.copy()).statut == "acceptee"  # v1 par défaut, inchangée


def test_parking_v2_config_has_100_valid_regions():
    from smartparking.localization import load_config
    v1 = load_config(ROOT / "configs" / "parking_auto.json")
    v2 = load_config(ROOT / "configs" / "parking_v2_ajuste.json")  # mêmes contrôles que la v1
    assert len(v2.regions) == 100 and [r.id for r in v2.regions] == [r.id for r in v1.regions]
    assert len({r.id for r in v2.regions}) == 100
    assert (v2.width, v2.height, v2.reference_image) == (v1.width, v1.height, v1.reference_image)
    for r in v2.regions:
        assert len(r.polygon) == 4
        assert all(isinstance(v, int) and 0 <= v < 640 for pt in r.polygon for v in pt)
        pts = np.array(r.polygon, np.float32)
        assert cv2.contourArea(pts) > 0


def test_parking_complet_config_extends_v2_without_overlap():
    from smartparking.config_v2 import polygon_iou_pairs
    from smartparking.localization import load_config
    v2 = load_config(ROOT / "configs" / "parking_v2_ajuste.json")
    full = load_config(ROOT / "configs" / "parking_complet.json")  # mêmes contrôles que la v1
    assert (full.width, full.height, full.reference_image) == (v2.width, v2.height, v2.reference_image)
    n = len(full.regions)
    assert n > 100
    assert [r.id for r in full.regions] == [f"P{i:03d}" for i in range(1, n + 1)]  # identifiants continus
    assert [r.polygon for r in full.regions[:100]] == [r.polygon for r in v2.regions]  # P001-P100 inchangées
    for r in full.regions:
        assert len(r.polygon) == 4 and cv2.contourArea(np.array(r.polygon, np.float32)) > 0
        assert all(isinstance(v, int) and 0 <= v < 640 for pt in r.polygon for v in pt)
    assert polygon_iou_pairs(full) == []


def test_spot_at_with_polygons():
    a = _spot("P001", (0, 0, 30, 40), 0)
    poly = {"P001": ((10, 0), (29, 0), (19, 39), (0, 39))}
    assert spot_at([a], 25, 2, poly) is a and spot_at([a], 2, 2, poly) is None  # coin hors du parallélogramme
    assert spot_at([a], 2, 2) is a                                               # rectangle v1


@pytest.mark.skipif(not V2_READY, reason="models/v2/ absent")
def test_analyse_v2_with_adjusted_config_draws_polygons():
    res = load_resources(ROOT)
    assert res.config_v2 is not None and res.config_v2_error == ""
    ok = analyse(res, res.reference.copy(), version="v2", config="v2")
    assert ok.statut == "acceptee" and ok.config == "v2" and ok.total == 100 and len(ok.polygons) == 100
    assert ok.preview.shape == res.reference.shape and ok.rendered.shape[0] > res.reference.shape[0]
    assert outcome_report(ok, None, res)["configuration"] == "configs/parking_v2_ajuste.json"
    v1conf = analyse(res, res.reference.copy(), version="v2", config="v1")
    assert v1conf.polygons is None and v1conf.config == "v1"
    assert analyse(res, res.reference.copy(), version="v1", config="v2").config == "v1"  # v1 : toujours parking_auto


@pytest.mark.skipif(not V2_READY, reason="models/v2/ absent")
def test_analyse_v2_complete_parking_classifies_every_region():
    res = load_resources(ROOT)
    assert res.config_complet is not None and res.config_complet_error == ""
    n = len(res.config_complet.regions)
    o = analyse(res, res.reference.copy(), version="v2", config="complet")
    assert o.statut == "acceptee" and o.config == "complet" and o.total == n == o.libres + o.occupees
    assert len(o.predictions) == n and len(o.polygons) == n and set(o.scores) == set(o.predictions)
    assert o.preview.shape == res.reference.shape
    report = outcome_report(o, None, res)
    assert report["configuration"] == "configs/parking_complet.json" and report["places_hors_protocole"] == n - 100
    with pytest.raises(ValueError):
        analyse(res, res.reference.copy(), version="v2", config="inconnue")


def test_effective_config_couples_version_and_configuration():
    from dataclasses import replace
    from smartparking.app_demo import effective_config
    res = load_resources(ROOT)
    assert effective_config(None, "v2") == "v1"
    assert effective_config(res, "v1") == "v1"                              # Version 1 : parking_auto.json
    if res.has_v2:
        assert effective_config(res, "v2") == "complet"                     # Version 2 : parking complet
        assert effective_config(replace(res, config_complet=None), "v2") == "v2"
        assert effective_config(replace(res, config_complet=None, config_v2=None), "v2") == "v1"
    assert effective_config(replace(res, pipeline_v2=None, info_v2=None), "v2") == "v1"
