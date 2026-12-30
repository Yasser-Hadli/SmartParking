from types import SimpleNamespace

import numpy as np

from smartparking import hybride_v3 as H
from smartparking import pipeline_v3 as P


def place(pid, points, state="libre", reliability="verifiee"):
    return P.PlaceResult(pid, reliability, state, -1.0, 0.1, np.array(points, float), None)


SQUARE = [[0, 0], [20, 0], [20, 20], [0, 20]]


def test_detector_suppresses_duplicate_tiles():
    raw = np.zeros((1, 3549, 85), dtype=np.float32)
    raw[0, 0, :4] = [5, 5, 0, 0]
    raw[0, 0, 4] = .9
    raw[0, 0, 7] = .9  # classe COCO voiture
    detector = H.Detector.__new__(H.Detector)
    detector.net = SimpleNamespace(setInput=lambda _: None, forward=lambda: raw)
    detections = detector.detect(np.zeros((100, 100, 3), np.uint8))
    assert len(detections) == 1
    assert detections[0].classe == 2


def test_association_ambiguity_and_unmatched():
    p = place("P001", SQUARE)
    q = place("P002", SQUARE)
    inside = H.Vehicle((2, 2, 18, 18), .9, 2)
    outside = H.Vehicle((30, 30, 40, 40), .8, 2)
    H.associate([inside, outside], [p, q])
    assert inside.statut == "association_ambiguë" and inside.place is None
    assert outside.statut == "sans_association" and outside.place is None


def test_conflict_abstains_and_keeps_model_prediction_intact(monkeypatch):
    p = place("P001", SQUARE)
    result = P.Analyse("analysee", None, "", [], {}, {}, [p], {"total": 1}, np.zeros((30, 30, 3), np.uint8))
    monkeypatch.setattr(P, "analyse", lambda *a, **k: result)
    det = SimpleNamespace(detect=lambda image: [H.Vehicle((2, 2, 18, 18), .9, 2)])
    output = H.analyse(result.image, None, det)
    assert output.places[0].etat == "incertaine"
    assert p.etat == "libre"
    assert output.vehicles[0].place == "P001"


def test_refused_image_never_runs_detector(monkeypatch):
    result = SimpleNamespace(statut="rejetee")
    monkeypatch.setattr(P, "analyse", lambda *a, **k: result)
    det = SimpleNamespace(detect=lambda _: (_ for _ in ()).throw(AssertionError("détection inattendue")))
    assert H.analyse(None, None, det) is result


def test_unreliable_region_is_not_reactivated(monkeypatch):
    p = place("P101", SQUARE, "non_fiable", "non_fiable")
    result = P.Analyse("analysee", None, "", [], {}, {}, [p], {"total": 1}, np.zeros((30, 30, 3), np.uint8))
    monkeypatch.setattr(P, "analyse", lambda *a, **k: result)
    det = SimpleNamespace(detect=lambda image: [H.Vehicle((2, 2, 18, 18), .9, 2)])
    out = H.analyse(result.image, None, det)
    assert out.places[0].etat == "non_fiable"
    assert out.vehicles[0].statut == "region_non_analysee"
