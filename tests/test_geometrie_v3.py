"""Géométrie V3 : signal « fond vide », cohérence temporelle, correction justifiée, niveaux de fiabilité."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from smartparking import geometrie_v3 as G

ROOT = Path(__file__).resolve().parents[1]


def _stack(n=300, seed=0):
    """Deux places côte à côte (x 20-60 et 60-100, y 20-60), occupées indépendamment ; voiture = signal 0,4."""
    rng = np.random.default_rng(seed)
    occ = rng.random((n, 2)) < 0.5
    s = np.full((n, 80, 140), 0.03, np.float32) + rng.normal(0, 0.01, (n, 80, 140)).astype(np.float32)
    for k, (x0, x1) in enumerate(((20, 60), (60, 100))):
        s[occ[:, k], 20:60, x0:x1] += 0.4
    return np.clip(s * G.EVIDENCE_SCALE, 0, 255).astype(np.uint8)


EXACT = np.array([[20, 20], [59, 20], [59, 59], [20, 59]], float)


def test_evidence_is_zero_for_identical_image():
    img = np.random.default_rng(0).integers(0, 256, (72, 128, 3), dtype=np.uint8)
    assert np.allclose(G.evidence(img, G.local_ratio(img)), 0)


def test_halves_partition_the_quad():
    area = lambda q: abs(cv2.contourArea(np.float32(q)))
    l, r, t, b = G.halves(EXACT)
    assert area(l) + area(r) == pytest.approx(area(EXACT))
    assert area(t) + area(b) == pytest.approx(area(EXACT))


def test_coherence_high_when_exact_low_when_straddling():
    st = _stack()
    exact = G.score_one(st, EXACT, 0.2)
    straddle = G.score_one(st, EXACT + [20, 0], 0.2)
    assert G.coherence(exact) > 0.9 and exact["occupation"] == pytest.approx(0.5, abs=0.1)
    assert G.coherence(straddle) < 0.3


def test_search_recovers_a_shifted_polygon():
    st = _stack()
    found, coh = G.search_shift(st, EXACT + [14, 6], 0.2)
    assert np.abs(found.mean(0) - EXACT.mean(0)).max() <= 3 and coh > 0.9


def test_decide_corrects_only_when_justified_and_flags_unused_places():
    train, valid = _stack(seed=1), _stack(seed=2)
    ok = G.decide(train, valid, EXACT, 0.2, 0.8, [], [])
    assert ok["statut"] == "estimee" and not ok["correction"]
    moved = G.decide(train, valid, EXACT + [16, 0], 0.2, 0.8, [], [])
    assert moved["statut"] == "estimee" and moved["correction"]
    empty = np.array([[105, 20], [135, 20], [135, 60], [105, 60]], float)   # zone jamais occupée
    nf = G.decide(train, valid, empty, 0.2, 0.8, [], [])
    assert nf["statut"] == "non_fiable" and "jamais occupée" in nf["motifs"][0]


def test_overlap_with_verified_place_is_never_reliable():
    train, valid = _stack(seed=1), _stack(seed=2)
    d = G.decide(train, valid, EXACT, 0.2, 0.8, [EXACT + [2, 0]], [])
    assert d["statut"] == "non_fiable" and any("place vérifiée" in m for m in d["motifs"])


def test_generated_configuration_keeps_all_256_places_with_a_reliability_level():
    cfg = json.loads((ROOT / "configs" / "parking_v3_256.json").read_text(encoding="utf-8"))
    ids = [r["id"] for r in cfg["regions"]]
    assert ids == [f"P{i:03d}" for i in range(1, 257)]
    levels = {r["id"]: r["fiabilite"] for r in cfg["regions"]}
    assert all(levels[f"P{i:03d}"] == "verifiee" for i in range(1, 101))
    assert set(levels.values()) <= {"verifiee", "estimee", "non_fiable"}
    for r in cfg["regions"]:
        if r["fiabilite"] == "non_fiable":
            assert r["motif"], f"{r['id']} : motif obligatoire pour une place non fiable"


def test_audit_report_is_consistent_with_configuration():
    rep = json.loads((ROOT / "annotations/v3/geometrie_auto/audit_rapport.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "configs" / "parking_v3_256.json").read_text(encoding="utf-8"))
    counts = {k: sum(1 for r in cfg["regions"] if r["fiabilite"] == k) for k in ("verifiee", "estimee", "non_fiable")}
    assert rep["effectifs"] == counts
    assert not set(rep["images_train"]) & set(rep["images_valid"])
    from smartparking.pklot_raw import load_allowed_dates
    allowed, _ = load_allowed_dates()
    assert all(allowed[n[:10]] == "train" for n in rep["images_aube"] + rep["images_train"])
    assert all(allowed[n[:10]] == "valid" for n in rep["images_valid"])
