"""Tests de la logique de l'outil d'annotation V3 (sans fenêtre graphique)."""
from pathlib import Path

import pytest

from smartparking import annotate_places as ap

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "annotations" / "v3"

A = ((10, 10), (30, 10), (30, 40), (10, 40))
B = ((50, 10), (70, 10), (70, 40), (50, 40))
C = ((90, 10), (110, 10), (110, 40), (90, 40))


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _session(tmp_path, annotator="A", clock=None):
    cands = [ap.Place("P101", A, "candidate"), ap.Place("P102", B, "candidate")]
    controls = {"img1": [ap.Place("P034", C, "controle")], "img2": [ap.Place("P050", C, "controle")]}
    kw = {"clock": clock} if clock else {}
    return ap.AnnotationSession(annotator, ["img1", "img2"], cands, controls, tmp_path / "labels", **kw)


def test_annotator_id_is_required(tmp_path):
    for bad in ("", "a b", "x" * 40, "../x"):
        with pytest.raises(ValueError):
            _session(tmp_path, annotator=bad)


def test_nothing_is_prefilled_and_no_file_written_at_start(tmp_path):
    s = _session(tmp_path)
    assert all(s.label(im, p.id) is None for im in s.images for p in s.places_for(im))
    assert s.missing("img1") == ["P101", "P102", "P034"]
    assert not (tmp_path / "labels").exists()


def test_controls_are_specific_to_each_image(tmp_path):
    s = _session(tmp_path)
    assert [p.id for p in s.places_for("img2")] == ["P101", "P102", "P050"]
    assert s.places_for("img1")[-1].kind == "controle"
    with pytest.raises(KeyError):
        s.places_for("image_hors_pilote")


def test_cycle_order_and_allowed_values(tmp_path):
    s = _session(tmp_path)
    assert [s.cycle("img1", "P101") for _ in range(4)] == [0, 1, -1, 0]
    for bad in (2, True, "1", -2):
        with pytest.raises(ValueError):
            s.set_label("img1", "P101", bad)
    with pytest.raises(KeyError):
        s.set_label("img1", "P050", 1)          # contrôle d'une autre image


def test_autosave_and_resume(tmp_path):
    s = _session(tmp_path)
    s.set_label("img1", "P101", 1)
    s.set_label("img1", "P034", -1)
    rows = ap._read_csv(s.labels_path)
    assert len(rows) == 2                        # seules les places annotées sont écrites
    assert {(r["place_id"], r["type"], r["label"]) for r in rows} == {("P101", "candidate", "1"),
                                                                     ("P034", "controle", "-1")}
    again = _session(tmp_path)
    assert again.label("img1", "P101") == 1 and again.label("img1", "P034") == -1
    assert again.label("img1", "P102") is None


def test_image_done_only_when_complete_and_undone_after_erase(tmp_path):
    s = _session(tmp_path)
    with pytest.raises(ValueError):
        s.mark_done("img1")
    for pid in ("P101", "P102", "P034"):
        s.set_label("img1", pid, 0)
    s.mark_done("img1")
    assert "img1" in _session(tmp_path).done
    s.set_label("img1", "P102", None)
    assert "img1" not in s.done and "img1" not in _session(tmp_path).done


def test_timer_accumulates_per_image(tmp_path):
    clk = Clock()
    s = _session(tmp_path, clock=clk)
    s.start_timer("img1")
    clk.t = 12.0
    s.start_timer("img2")                        # arrête img1
    clk.t = 20.0
    s.stop_timer()
    s.start_timer("img1")
    clk.t = 23.0
    s.stop_timer()
    assert s.seconds == {"img1": 15.0, "img2": 8.0}
    assert _session(tmp_path).seconds == {"img1": 15.0, "img2": 8.0}


def test_geometry_review_rules(tmp_path):
    s = _session(tmp_path)
    s.set_decision("P101", "valide")
    moved = ((12, 10), (30, 10), (30, 40), (10, 40))
    with pytest.raises(ValueError):
        s.set_decision("P102", "valide", moved)            # déplacer impose « a_corriger »
    s.set_decision("P102", "a_corriger", moved, "coin gauche")
    with pytest.raises(ValueError):
        s.set_decision("P102", "a_corriger", ((0, 0), (1300, 0), (1, 1), (0, 1)))
    with pytest.raises(KeyError):
        s.set_decision("P034", "valide")                   # P001–P100 : géométrie XML, hors revue
    with pytest.raises(ValueError):
        s.set_decision("P101", "peut-etre")
    again = _session(tmp_path)
    assert again.geometry["P102"]["points"] == moved and again.current_points("P101") == A
    row = {r["place_id"]: r for r in ap._read_csv(again.geometry_path)}["P102"]
    assert row["points_origine"] == "50 10;70 10;70 40;50 40" and row["commentaire"] == "coin gauche"


def test_place_hit_testing():
    places = [ap.Place("P101", A, "candidate"), ap.Place("P102", B, "candidate")]
    assert ap.place_at(20, 20, places).id == "P101"
    assert ap.place_at(60, 30, places).id == "P102"
    assert ap.place_at(40, 20, places) is None


def test_tool_never_uses_models_or_xml_states():
    src = Path(ap.__file__).read_text(encoding="utf-8")
    for forbidden in ("joblib", "classifier", "pipeline_v2", "decision_function", "occupied", "parse_xml"):
        assert forbidden not in src


@pytest.mark.skipif(not (V3 / "pilote" / "selection_pilote.csv").exists(), reason="annotations/v3 non générées")
def test_load_real_pilot_inputs():
    images, candidates, controls = ap.load_inputs(V3)
    assert len(images) == 10 and len(candidates) == 156
    assert all(p.kind == "candidate" and int(p.id[1:]) >= 101 for p in candidates)
    assert all(len(controls[im]) == 10 and all(p.kind == "controle" and int(p.id[1:]) <= 100 for p in controls[im])
               for im in images)
    assert all(len(p.points) == 4 for im in images for p in controls[im])
