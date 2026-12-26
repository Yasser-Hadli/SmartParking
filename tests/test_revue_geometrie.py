"""Tests de la revue géométrique V3 (smartparking.revue_geometrie) — sans fenêtre, sans données Test."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from smartparking import revue_geometrie as rg

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "annotations" / "v3"


def _quad(x, y, w=30, h=40, lean=0):
    return ((x + lean, y), (x + w + lean, y), (x + w, y + h), (x, y + h))


# ----------------------------------------------------------------- géométrie de base
def test_order_quad_area_convexity_and_crossing():
    q = ((40, 50), (10, 10), (10, 50), (40, 10))
    assert rg.order_quad(q) == ((10, 10), (40, 10), (40, 50), (10, 50))
    assert rg.polygon_area(rg.order_quad(q)) == 1200
    assert rg.is_convex(_quad(0, 0)) and not rg.is_self_intersecting(_quad(0, 0))
    assert rg.is_self_intersecting(((0, 0), (30, 40), (30, 0), (0, 40)))          # « nœud papillon »
    assert not rg.is_convex(((0, 0), (30, 0), (10, 10), (0, 30)))


def test_iou_overlap_and_inside_fraction():
    a, b = _quad(0, 0), _quad(15, 0)
    assert rg.polygon_iou(a, a) == pytest.approx(1.0, abs=0.02)
    assert rg.polygon_iou(a, b) == pytest.approx(1 / 3, abs=0.03)
    assert rg.overlap_fraction(a, b) == pytest.approx(0.5, abs=0.03)
    assert rg.polygon_iou(a, _quad(100, 0)) == 0
    assert rg.clip_fraction_inside(_quad(-15, 100)) == pytest.approx(0.5, abs=0.01)
    assert rg.clip_fraction_inside(_quad(500, 300)) == 1.0


# ----------------------------------------------------------------- mode rangée (1b)
def test_row_polygons_split_the_quadrilateral_contiguously():
    polys = rg.row_polygons([(100, 100), (400, 100), (400, 160), (100, 160)], 10)
    assert len(polys) == 10
    assert polys[0][0] == pytest.approx((100, 100)) and polys[-1][2] == pytest.approx((400, 160))
    for a, b in zip(polys, polys[1:]):                      # bords partagés, sans trou ni chevauchement
        assert a[1] == pytest.approx(b[0], abs=1e-3) and a[2] == pytest.approx(b[3], abs=1e-3)
    assert [round(p[1][0] - p[0][0]) for p in polys] == [30] * 10


def test_row_polygons_follow_perspective_and_validate_inputs():
    polys = rg.row_polygons([(100, 100), (300, 100), (360, 200), (40, 200)], 4)   # trapèze
    assert all(rg.is_convex(p) for p in polys)
    with pytest.raises(ValueError):
        rg.row_polygons([(0, 0), (100, 0), (0, 50), (100, 50)], 3)                 # coins croisés
    for bad in (0, 41, 2.5, True):
        with pytest.raises(ValueError):
            rg.row_polygons([(0, 0), (100, 0), (100, 50), (0, 50)], bad)


# ----------------------------------------------------------------- extrapolation (1a)
def test_extrapolation_continues_a_regular_row_exactly():
    row = [_quad(300 + 35 * i, 200, lean=5) for i in range(8)]
    left = rg.extrapolate_row(row, "gauche", 2)
    assert left["continuite_justifiee"] and left["rms_px"] < 1e-6
    flat = lambda q: [v for p in q for v in p]
    assert flat(left["polygons"][0]) == pytest.approx(flat(rg.order_quad(_quad(265, 200, lean=5))))
    assert flat(left["polygons"][1]) == pytest.approx(flat(rg.order_quad(_quad(230, 200, lean=5))))
    right = rg.extrapolate_row(row, "droite", 1)
    assert flat(right["polygons"][0]) == pytest.approx(flat(rg.order_quad(_quad(580, 200, lean=5))))


def test_extrapolation_refuses_irregular_rows():
    xs = [300, 330, 400, 410, 500, 505]
    res = rg.extrapolate_row([_quad(x, 200) for x in xs], "gauche", 1)
    assert not res["continuite_justifiee"]
    with pytest.raises(ValueError):
        rg.extrapolate_row([_quad(0, 0), _quad(40, 0)], "gauche", 1)


def test_build_proposals_never_validates_and_marks_proposed_rejections():
    xml = {f"P{8 * r + i:03d}": _quad(400 + 35 * i, 100 + 100 * r) for r in range(4) for i in range(1, 9)}
    cand = {f"P{i}": _quad(300, 200) for i in range(225, 249)}
    data = rg.build_proposals(cand, xml)
    ids = [r["id"] for r in data["propositions"]]
    assert ids == [f"P{i}" for i in range(225, 249)]                        # P249+ jamais extrapolées
    assert {r["statut"] for r in data["propositions"]} <= {"proposition_non_validee", "rejet_propose", "non_propose"}
    assert {r["id"] for r in data["propositions"] if r["statut"] == "rejet_propose"} == set(rg.REJECTION_PROPOSED)
    assert "NON VALIDÉES" in data["avertissement"]


# ----------------------------------------------------------------- contrôles (alertes)
def test_checks_blocking_and_informative_alerts():
    xml = {"P001": _quad(500, 300)}
    codes = lambda alerts: {a.code: a.bloquant for a in alerts}
    assert codes(rg.check_polygon("P101", _quad(1270, 10), {}, xml)) == {"hors_image": True}
    assert codes(rg.check_polygon("P101", ((10, 10), (40, 50), (40, 10), (10, 50)), {}, xml)).get("croise")
    c = codes(rg.check_polygon("P101", _quad(100, 100), {"P102": _quad(110, 100)}, xml))
    assert c.get("chevauchement") is False                                  # alerte, pas décision
    assert codes(rg.check_polygon("P101", _quad(505, 300), {}, xml)).get("chevauchement_xml") is False
    tilted = ((100, 100), (130, 100), (160, 140), (130, 140))
    assert codes(rg.check_polygon("P101", tilted, {"P102": _quad(200, 100), "P103": _quad(240, 100)}, {})) \
        .get("orientation") is False


# ----------------------------------------------------------------- session : décisions, historique, reprise
def _session(tmp_path, reviewer="A", proposals=None):
    cand = {"P101": _quad(100, 100), "P102": _quad(140, 100), "P103": _quad(180, 100),
            "P225": _quad(400, 300), "P239": _quad(600, 300)}
    props = proposals if proposals is not None else {
        "P225": dict(id="P225", statut="proposition_non_validee", points=[list(p) for p in _quad(405, 300)]),
        "P239": dict(id="P239", statut="rejet_propose", points=[list(p) for p in _quad(600, 300)])}
    return rg.ReviewSession(reviewer, cand, props, {"P001": _quad(800, 500)}, tmp_path)


def test_session_starts_undecided_and_writes_nothing(tmp_path):
    s = _session(tmp_path)
    assert all(v["decision"] is None for v in s.state.values())
    assert s.progress()["a_revoir"] == 5
    assert not (tmp_path / "revues").exists()                    # aucune écriture avant une action
    assert s.state["P239"]["decision"] is None                    # rejet proposé ≠ rejet


def test_decision_rules(tmp_path):
    s = _session(tmp_path)
    with pytest.raises(ValueError):
        s.decide("P225", "adopter_proposition")                   # proposition non affichée
    s.show_proposal("P225")
    s.decide("P225", "adopter_proposition")
    assert s.points("P225") == rg.as_points(_quad(405, 300)) and s.state["P225"]["source"] == "extrapolation"
    with pytest.raises(ValueError):
        s.decide("P101", "corriger")                              # aucun sommet déplacé
    with pytest.raises(ValueError):
        s.decide("P101", "rejeter")                               # rejet sans motif
    with pytest.raises(ValueError):
        s.show_proposal("P101")
    s.set_points("P101", ((1270, 100), (1290, 100), (1290, 140), (1270, 140)))
    with pytest.raises(ValueError, match="invalide"):
        s.decide("P101", "corriger")                              # alerte bloquante : hors image
    s.decide("P101", "rejeter", "pas une place")
    s.decide("P102", "conserver_original")
    assert s.progress()["rejeter"] == 1 and s.progress()["conserver_original"] == 1


def test_history_is_append_only_and_replay_resumes_the_session(tmp_path):
    s = _session(tmp_path)
    s.set_points("P101", _quad(101, 100))
    first = (s.dir / "historique.csv").read_text(encoding="utf-8")
    s.decide("P101", "corriger", "décalé d'un pixel")
    s.show_proposal("P225")
    s.undo("P225")
    text = (s.dir / "historique.csv").read_text(encoding="utf-8")
    assert text.startswith(first)                                 # jamais réécrit, seulement complété
    rows = list(csv.DictReader(open(s.dir / "historique.csv", encoding="utf-8")))
    assert [r["action"] for r in rows] == ["deplacer_sommets", "decision", "afficher_proposition", "annulation"]
    assert [int(r["seq"]) for r in rows] == [1, 2, 3, 4]
    resumed = _session(tmp_path)
    assert resumed.state == s.state                               # reprise exacte
    assert resumed.state["P225"]["source"] == "original" and resumed.state["P101"]["decision"] == "corriger"
    state = list(csv.DictReader(open(s.dir / "decisions.csv", encoding="utf-8")))
    assert {r["place_id"] for r in state} == set(s.state) and all(r["reviseur"] == "A" for r in state)


def test_row_mode_generates_proposals_without_deciding(tmp_path):
    s = _session(tmp_path)
    group = rg.group_of("P101")
    done = s.apply_row(group, "P101", [(100, 100), (220, 100), (220, 140), (100, 140)], 3)
    assert done == ["P101", "P102", "P103"]
    assert all(s.state[p]["source"] == "rangee" and s.state[p]["decision"] is None for p in done)
    s.decide("P102", "adopter_proposition")
    with pytest.raises(ValueError):
        s.apply_row(group, "P131", [(100, 100), (220, 100), (220, 140), (100, 140)], 3)    # dépasse le groupe
    with pytest.raises(ValueError):
        s.apply_row(rg.group_of("P225"), "P225", [(0, 0), (10, 0), (10, 10), (0, 10)], 1)  # hors P101–P224


def test_reviewers_are_isolated(tmp_path):
    a = _session(tmp_path, "A")
    a.decide("P101", "rejeter", "herbe")
    b = _session(tmp_path, "B")
    assert all(v["decision"] is None for v in b.state.values())   # B ne voit rien des décisions de A
    b.decide("P101", "conserver_original")
    assert (tmp_path / "revues" / "A" / "decisions.csv").exists() and (tmp_path / "revues" / "B" / "decisions.csv").exists()
    assert _session(tmp_path, "A").state["P101"]["decision"] == "rejeter"
    hist = tmp_path / "revues" / "A" / "historique.csv"            # historique d'un autre réviseur refusé
    (tmp_path / "revues" / "C").mkdir(parents=True)
    (tmp_path / "revues" / "C" / "historique.csv").write_bytes(hist.read_bytes())
    with pytest.raises(ValueError, match="autre réviseur"):
        _session(tmp_path, "C")
    with pytest.raises(ValueError):
        _session(tmp_path, "../A")


# ----------------------------------------------------------------- double revue : comparaison et exclusion
def test_comparison_and_retained_places_exclude_rejections_and_unresolved():
    q = rg.as_points(_quad(100, 100))
    a = {"P101": dict(points=q, decision="conserver_original"), "P102": dict(points=q, decision="rejeter"),
         "P103": dict(points=q, decision="corriger"), "P104": dict(points=q, decision="conserver_original"),
         "P105": dict(points=q, decision=None), "P106": dict(points=q, decision="rejeter")}
    b = {"P101": dict(points=rg.as_points(_quad(101, 100)), decision="corriger"),
         "P102": dict(points=q, decision="conserver_original"),
         "P103": dict(points=rg.as_points(_quad(120, 100)), decision="corriger"),
         "P104": dict(points=q, decision="rejeter"), "P105": dict(points=q, decision="conserver_original"),
         "P106": dict(points=q, decision="rejeter")}
    rows = {r["place_id"]: r for r in rg.compare_reviews(a, b)}
    assert rows["P101"]["accord"] == 1 and rows["P106"]["accord"] == 1
    assert rows["P102"]["accord"] == 0 and rows["P103"]["accord"] == 0 and rows["P105"]["motif"] == "revue incomplète"
    kept = rg.retained_places(a, b, arbitrage={"P103": dict(decision="retenir", points=q)})
    assert set(kept) == {"P101", "P103"}                          # rejets, désaccords non arbitrés : exclus
    assert kept["P101"] == rg.as_points(np.asarray(_quad(100.5, 100)))
    assert "P104" not in rg.retained_places(a, b, arbitrage={"P104": dict(decision="exclure")})


# ----------------------------------------------------------------- fichiers du dépôt
needs_geo = pytest.mark.skipif(not (V3 / "geometrie" / "propositions_extrapolees_1280.json").exists(),
                               reason="propositions non générées")


def test_row_groups_cover_the_156_candidates_once():
    ids = [p for g in rg.ROW_GROUPS for p in rg.group_ids(g)]
    assert ids == [f"P{i}" for i in range(101, 257)]
    assert set(rg.ROW_MODE_GROUPS) == {g for g in rg.ROW_GROUPS if rg.ROW_GROUPS[g][1] <= 224}


@needs_geo
def test_generated_proposals_are_separate_and_unvalidated():
    cand_path = V3 / "pilote" / "geometrie_candidates_1280.json"
    cand = json.loads(cand_path.read_text(encoding="utf-8"))
    assert {r["statut"] for r in cand["regions"]} == {"candidat"}          # fichier d'origine intact
    props = json.loads((V3 / "geometrie" / "propositions_extrapolees_1280.json").read_text(encoding="utf-8"))
    ids = [r["id"] for r in props["propositions"]]
    assert ids == [f"P{i}" for i in range(225, 249)]
    for r in props["propositions"]:
        assert r["statut"] in ("proposition_non_validee", "rejet_propose", "non_propose")
        if r["points"]:
            assert all(0 <= x < 1280 and 0 <= y < 720 for x, y in r["points"])
            assert not rg.is_self_intersecting(r["points"])
    assert {r["id"] for r in props["propositions"] if r["statut"] == "rejet_propose"} == {"P239", "P245", "P248"}
    # régénérer redonne exactement le même contenu, sans écraser
    assert rg.write_proposals(V3)[1] == "inchangé"
    assert hashlib.sha256(cand_path.read_bytes()).hexdigest() == \
        "954cd8861561b50ae608ab5154f6c9e5230d97c33112c92dd3c6eaa0802dfdeb"


@needs_geo
def test_xml_rows_match_v1_rows():
    rows = rg.xml_rows(rg.load_xml_polygons(V3))
    assert {k: len(v) for k, v in rows.items()} == {"R1": 22, "R2": 22, "R3": 22, "R4": 22, "R5": 12}
    assert sorted(rows["R5"]) == [f"P{i:03d}" for i in range(89, 101)]


@needs_geo
def test_write_proposals_refuses_to_overwrite_different_content(tmp_path):
    import shutil
    for sub in ("pilote", "geometrie"):
        shutil.copytree(V3 / sub, tmp_path / sub, ignore=shutil.ignore_patterns("revues", "figures"))
    shutil.copy(V3 / "correspondance_p001_p100_xml.csv", tmp_path)
    path = tmp_path / "geometrie" / "propositions_extrapolees_1280.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["propositions"][0]["statut"] = "modifie"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RuntimeError):
        rg.write_proposals(tmp_path)


def test_module_reads_no_state_and_no_model():
    src = Path(rg.__file__).read_text(encoding="utf-8")
    for forbidden in ("occupied", "sklearn", "joblib", "predict", "parse_xml", "taux_occupation"):
        assert forbidden not in src


# ----------------------------------------------------------------- arbitrage et géométrie validée
def _two_reviews(root, leave_undecided=None):
    """Deux revues SYNTHÉTIQUES sous root/geometrie (dossier temporaire ; aucune revue réelle)."""
    cand = {"P101": _quad(100, 100), "P102": _quad(140, 100), "P103": _quad(180, 100),
            "P225": _quad(400, 300), "P239": _quad(600, 300)}
    (root / "pilote").mkdir(parents=True, exist_ok=True)
    (root / "pilote" / "geometrie_candidates_1280.json").write_text(json.dumps(
        dict(regions=[dict(id=k, statut="candidat", points=[list(p) for p in v]) for k, v in cand.items()])),
        encoding="utf-8")
    a, b = (_session(root / "geometrie", r) for r in ("A", "B"))
    for s in (a, b):
        s.decide("P101", "conserver_original")                       # accord : retenue
        s.decide("P239", "rejeter", "herbe")                         # rejet commun : exclue
        s.decide("P225", "conserver_original")
    a.decide("P102", "conserver_original"); b.decide("P102", "rejeter", "allée")     # désaccord -> arbitré
    a.decide("P103", "conserver_original")
    if leave_undecided != "P103":
        b.decide("P103", "rejeter", "doute")                         # désaccord non arbitré
    return a, b


def test_comparison_arbitration_and_validation_end_to_end(tmp_path):
    _two_reviews(tmp_path)
    path, arb, missing = rg.write_comparison(tmp_path)
    rows = list(csv.DictReader(open(arb, encoding="utf-8")))
    assert [r["place_id"] for r in rows] == ["P102", "P103"] and all(r["decision"] == "" for r in rows)
    with pytest.raises(ValueError):
        rg.write_validated(tmp_path, reviewers=("A", "C"))           # revue C inexistante
    rows[0].update(decision="retenir", source_points="A", arbitres="A B arbitre")   # arbitrage simulé (test)
    with open(arb, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rg.ARBITRATION_FIELDS)
        w.writeheader()
        w.writerows(rows)
    before = arb.read_bytes()
    assert rg.write_comparison(tmp_path)[2] == [] and arb.read_bytes() == before     # jamais réécrit
    out, status = rg.write_validated(tmp_path)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert status == "écrit" and data["statut"] == "valide_apres_double_revue"
    assert {p["id"]: p["origine"] for p in data["places"]} == {"P101": "accord", "P102": "arbitrage", "P225": "accord"}
    assert {e["id"]: e["motif"] for e in data["exclues"]} == {"P103": "désaccord non arbitré", "P239": "rejet commun"}
    assert set(data["sources_sha256"]) == {"geometrie/revues/A/decisions.csv", "geometrie/revues/B/decisions.csv",
                                           "geometrie/arbitrage.csv"}
    assert rg.write_validated(tmp_path)[1] == "inchangé"
    data["places"].pop()
    out.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RuntimeError):
        rg.write_validated(tmp_path)                                 # jamais écrasé si le contenu diffère


def test_validation_refuses_incomplete_reviews(tmp_path):
    a, b = _two_reviews(tmp_path, leave_undecided="P103")
    with pytest.raises(ValueError, match="incomplète"):
        rg.build_validated(a.state, b.state, {}, sorted(a.state))


def test_build_validated_from_complete_reviews():
    q = rg.as_points(_quad(100, 100))
    a = {p: dict(points=q, decision="conserver_original") for p in ("P101", "P102", "P103", "P104")}
    b = dict(a)
    b["P102"] = dict(points=q, decision="rejeter")
    b["P103"] = dict(points=q, decision="rejeter")
    b["P104"] = dict(points=q, decision="rejeter")
    a["P104"] = dict(points=q, decision="rejeter")
    arb = {"P102": dict(decision="retenir", points=rg.as_points(_quad(102, 100)))}
    data = rg.build_validated(a, b, arb, ["P101", "P102", "P103", "P104"])
    assert [(p["id"], p["origine"]) for p in data["places"]] == [("P101", "accord"), ("P102", "arbitrage")]
    assert {e["id"]: e["motif"] for e in data["exclues"]} == {"P103": "désaccord non arbitré", "P104": "rejet commun"}
    assert data["statut"] == "valide_apres_double_revue"
    bad = {"P102": dict(decision="retenir", points=((1270, 10), (1300, 10), (1300, 40), (1270, 40)))}
    with pytest.raises(ValueError, match="invalide"):
        rg.build_validated(a, b, bad, ["P101", "P102", "P103", "P104"])
    with pytest.raises(ValueError, match="incomplète"):
        rg.build_validated(a, {**b, "P101": dict(points=q, decision=None)}, arb, ["P101", "P102", "P103", "P104"])


def test_arbitration_file_rules(tmp_path):
    q = rg.as_points(_quad(100, 100))
    a = {"P101": dict(points=q, decision="conserver_original")}
    b = {"P101": dict(points=rg.as_points(_quad(130, 100)), decision="corriger")}
    path = tmp_path / "arbitrage.csv"
    def write(**kw):
        row = dict(place_id="P101", motif="", decision_a="", decision_b="", iou="", decision="", source_points="",
                   points="", arbitres="", commentaire="")
        row.update(kw)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rg.ARBITRATION_FIELDS); w.writeheader(); w.writerow(row)
    write()
    assert rg.load_arbitration(path, a, b) == {}                     # vide = non arbitré
    write(decision="retenir", source_points="B", arbitres="A,B,C")
    assert rg.load_arbitration(path, a, b)["P101"]["points"] == b["P101"]["points"]
    write(decision="retenir", source_points="B", arbitres="")
    with pytest.raises(ValueError, match="arbitres"):
        rg.load_arbitration(path, a, b)
    write(decision="garder", arbitres="X")
    with pytest.raises(ValueError):
        rg.load_arbitration(path, a, b)
