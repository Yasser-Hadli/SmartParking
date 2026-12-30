import json

import pytest

from smartparking import pipeline_ufpr04 as U
from smartparking.construction_ufpr04 import build
from smartparking.evaluation_ufpr04 import evaluate


def test_loads_fixed_camera_and_validation_threshold():
    model = U.load_model()
    assert len(model.places) == 28
    assert model.info["incertitude"]["seuil"] == pytest.approx(.15)
    assert model.info["incertitude"]["accord_fond_pour"] == []


def test_configuration_tampering_is_refused(tmp_path, monkeypatch):
    cfg = json.loads(U.CONFIG.read_text(encoding="utf-8"))
    cfg["regions"][0]["points"][0][0] += 1
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setattr(U, "CONFIG", path)
    with pytest.raises(ValueError, match="Empreinte invalide"):
        U.load_model()


def test_inference_does_not_read_labels(monkeypatch):
    class Result:
        places = []

    sentinel = Result()
    monkeypatch.setattr(U.P, "analyse", lambda image, model, contourner_cadrage: sentinel)
    assert U.analyse(object(), object()) is sentinel


def test_build_uses_train_geometry_not_occupancy():
    square = [[[.1, .2], [.2, .2], [.2, .3], [.1, .3]]]
    spots = [dict(space_id=i, points=square, occupancy_status="occupied") for i in range(1, 29)]
    sample = dict(source="ufpr04", parking_spaces=dict(polylines=spots))
    first = build(sample)
    for spot in spots:
        spot["occupancy_status"] = "not occupied"
    assert build(sample) == first
    assert first["regions"][0]["points"][0] == [128, 144]


def test_baseline_calibration_refuses_demo(tmp_path):
    with pytest.raises(ValueError, match="réservée à Validation"):
        evaluate("demo", tmp_path, baseline_v3=True)


def test_different_camera_is_refused():
    image = U.D.read_bgr(U.ROOT / "demo_images/v3/03_charge_2012-10-17_07_59_36.jpg")
    result = U.analyse(image, U.load_model())
    assert result.statut == "rejetee"
    assert result.etape_refus == "cadrage"
    assert result.places == []
