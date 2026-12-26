"""Pipeline V3 : format, qualité, cadrage, incertitude, bilan, refus sans prédiction, modèle gelé."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from smartparking import pipeline_v3 as P

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ sans modèle
def test_format_checks():
    with pytest.raises(P.ImageRejetee) as e:
        P.normalize_input(np.zeros((100, 100, 3), np.uint8))
    assert e.value.etape == "format"
    with pytest.raises(P.ImageRejetee):
        P.normalize_input(np.zeros((900, 480, 3), np.uint8))          # portrait
    with pytest.raises(P.ImageRejetee):
        P.normalize_input(np.zeros((720, 1280, 3), np.float32))
    img, info = P.normalize_input(np.zeros((640, 640), np.uint8))     # export carré, niveaux de gris
    assert img.shape == (720, 1280, 3) and info["resolution_inferieure"]
    img, info = P.normalize_input(np.zeros((720, 1280, 4), np.uint8))
    assert img.shape == (720, 1280, 3) and not info["redimensionnee"]


def test_quality_verdict_levels():
    seuils = {"nettete": {"rejet": 10.0, "avertissement": 50.0}, "luminosite": {"rejet": 20.0, "avertissement": None}}
    assert P.quality_verdict(dict(luminosite=100, contraste=40, nettete=200), seuils)[0] == "ok"
    assert P.quality_verdict(dict(luminosite=100, contraste=40, nettete=30), seuils)[0] == "avertissement"
    v, msgs = P.quality_verdict(dict(luminosite=10, contraste=40, nettete=200), seuils)
    assert v == "rejet" and "sombre" in msgs[0]


def test_states_with_margin():
    assert P.states(np.array([-1.0, -0.1, 0.05, 0.9]), 0.0, 0.2) == ["libre", "incertaine", "incertaine", "occupee"]
    assert P.states(np.array([-0.01, 0.01]), 0.0, 0.0) == ["libre", "occupee"]


# ------------------------------------------------------------------ modèle gelé
@pytest.fixture(scope="module")
def model():
    return P.load_model()


def test_frozen_model_integrity(model):
    info = model.info
    assert len(model.places) == 256
    assert info["perimetre"]["verifiee"] == 100
    assert sum(info["perimetre"][k] for k in ("verifiee", "estimee", "non_fiable")) == 256
    assert isinstance(info["test"], str) and "non évalué" in info["test"]          # Test jamais lu
    assert int(model.pipeline.n_features_in_) == info["variante"]["dimension"]


def test_reference_image_is_analysed_completely(model):
    r = P.analyse(model.reference, model)
    assert r.statut == "analysee" and r.cadrage["verdict"] == "accepte"
    b = r.bilan()
    assert b["toutes"]["total"] == 256 and sum(b["toutes"][e] for e in P.ETATS) == 256
    assert b["verifiees"]["total"] == 100 and b["verifiees"]["non_fiable"] == 0
    assert b["non_fiables"] == model.info["perimetre"]["non_fiable"]
    for p in r.places:
        assert (p.etat == "non_fiable") == (p.fiabilite == "non_fiable")
    assert P.render(r).shape == (720, 1280, 3)
    pid = r.places[0]
    c = pid.polygon.mean(0)
    assert P.place_at(r, *c).id == pid.id


def test_small_drift_is_corrected_and_large_shift_refused(model):
    M = np.float32([[1, 0, 6], [0, 1, 4]])
    small = cv2.warpAffine(model.reference, M, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
    r = P.analyse(small, model)
    assert r.statut == "analysee" and r.cadrage["max_corner_shift_px"] < 12
    M = np.float32([[1, 0, 60], [0, 1, 40]])
    big = cv2.warpAffine(model.reference, M, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
    r = P.analyse(big, model)
    assert r.statut == "rejetee" and r.etape_refus == "cadrage" and r.places == []


def test_diagnostic_bypass_is_flagged(model):
    M = np.float32([[1, 0, 60], [0, 1, 40]])
    big = cv2.warpAffine(model.reference, M, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
    r = P.analyse(big, model, contourner_cadrage=True)
    assert r.statut == "analysee" and r.diagnostic and any("DIAGNOSTIC" in a for a in r.avertissements)


def test_unreadable_quality_is_refused_without_predictions(model):
    flat = np.full((720, 1280, 3), 3, np.uint8)
    r = P.analyse(flat, model)
    assert r.statut == "rejetee" and r.places == [] and r.etape_refus in ("qualite", "cadrage")


def test_analysis_is_deterministic(model):
    a, b = P.analyse(model.reference, model), P.analyse(model.reference, model)
    assert [(p.etat, p.score) for p in a.places] == [(p.etat, p.score) for p in b.places]


def test_report_is_json_serialisable(model):
    r = P.analyse(model.reference, model)
    rep = json.loads(json.dumps(P.report(r, "ref"), default=float))
    assert len(rep["places"]) == 256 and rep["bilan"]["toutes"]["total"] == 256


def test_functionally_disabled_places_are_never_classified(model):
    desact = model.info["fiabilite_fonctionnelle"]["places_desactivees"]
    by_id = {p.id: p for p in model.places}
    for pid, motif in desact.items():
        assert by_id[pid].fiabilite == "non_fiable" and "fiabilité fonctionnelle" in by_id[pid].motif
        assert not pid <= "P100"                       # seules des places estimées peuvent être désactivées
    for k in ("verifiee", "estimee", "non_fiable"):
        assert sum(p.fiabilite == k for p in model.places) == model.info["perimetre"][k]


def test_framing_measures_are_recorded(model):
    c = model.info["cadrage"]
    assert c["train"]["total"] == 141 and c["validation"]["total"] == 50
    for case in c["deplacements_synthetiques"].values():
        assert case["refusees"] == case["total"]           # toute caméra déplacée synthétique est refusée


def test_rejection_reason_is_listed_first():
    seuils = {"luminosite": {"rejet": None, "avertissement": 80.0}, "contraste": {"rejet": 18.0, "avertissement": 21.0}}
    v, msgs = P.quality_verdict(dict(luminosite=30, contraste=5, nettete=500), seuils)
    assert v == "rejet" and msgs[0].startswith("Contraste trop faible")
