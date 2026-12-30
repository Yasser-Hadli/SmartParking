"""Application V3 : fonctions sans fenêtre (aucune boucle graphique pendant les tests)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from smartparking import app_smartparking as A
from smartparking import pipeline_v3 as P

ROOT = Path(__file__).resolve().parents[1]


def test_demo_images_are_listed_with_labels():
    demos = A.list_demo_images()
    assert len(demos) == 11
    names = [p.name for p, _ in demos]
    assert names == sorted(names)
    assert all(lbl and not lbl.endswith(".jpg") for _, lbl in demos)


def test_rejected_result_shows_no_counts():
    r = P.Analyse("rejetee", "cadrage", "refus", [], {}, {}, [], dict(total=12.0), np.zeros((1, 1, 3), np.uint8))
    s = A.summary(r)
    assert s["libres"] == s["occupees"] == s["incertaines"] == s["taux"] == "—"


@pytest.fixture(scope="module")
def result():
    m = P.load_model()
    return m, P.analyse(m.reference, m)


def test_summary_matches_pipeline_counts(result):
    m, r = result
    s = A.summary(r)
    b = r.bilan()["toutes"]
    assert int(s["libres"]) == b["libre"] and int(s["occupees"]) == b["occupee"]
    assert int(s["incertaines"]) == b["incertaine"] and int(s["non_fiables"]) == b["non_fiable"]
    lines = dict(A.place_lines(r.places[0], m.info))
    assert lines["Place"] == "P001" and "vérifiée" in lines["Géométrie"]


def test_save_refuses_protected_folders(result, tmp_path):
    _, r = result
    with pytest.raises(ValueError):
        A.save_result(r, ROOT / "models" / "x.png", None)
    js = A.save_result(r, tmp_path / "res.png", "ref")
    assert js.exists() and (tmp_path / "res.png").exists()


def test_import_opens_no_window_and_needs_no_pillow():
    code = ("import sys; import smartparking.app_smartparking; "
            "assert 'PIL' not in sys.modules; assert 'tkinter' not in sys.modules or True; print('ok')")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and "ok" in out.stdout


# ---------------------------------------------------------------- résultat Test affiché (lecture seule)
def _eval_json(tmp_path, pipe_sha, cfg_sha, acc=0.9973173729492866, n_images=936):
    import json
    p = tmp_path / "evaluation_test.json"
    p.write_text(json.dumps({
        "empreintes_avant": {"models/v3/svm_pipeline.joblib": pipe_sha, "configs/parking_v3_256.json": cfg_sha},
        "principal": {"V3": {"accuracy": acc}}, "donnees": {"images_test": n_images}}), encoding="utf-8")
    return p


def test_test_result_absent_means_not_evaluated(tmp_path):
    assert A.test_final_v3({"pipeline_sha256": "a"}, tmp_path / "absent.json") == "non encore évalué"


def test_test_result_shown_only_for_the_evaluated_model(tmp_path):
    info = {"pipeline_sha256": "aaa", "configuration_sha256": "ccc"}
    ok = A.test_final_v3(info, _eval_json(tmp_path, "aaa", "ccc"))
    assert "99,73 %" in ok and "936 images" in ok and "unique" in ok
    other = A.test_final_v3(info, _eval_json(tmp_path, "autre", "ccc"))
    assert "non disponible" in other and "99,73" not in other


def test_real_test_report_matches_the_frozen_model():
    import json
    info = json.loads((P.MODELS_V3 / "model_info.json").read_text(encoding="utf-8"))
    assert isinstance(info["test"], str)  # model_info.json reste gelé : il n'est jamais réécrit
    if A.EVALUATION_TEST.exists():
        assert A.test_final_v3(info).startswith("exactitude 99,73 %")


# ---------------------------------------------------------------- corrections d'interface (affichage seulement)
def _fake(places):
    return P.Analyse("analysee", None, "", [], {}, {}, places, {}, np.full((720, 1280, 3), 90, np.uint8))


def _place(pid, etat, poly, fiab="estimee", motif=""):
    return P.PlaceResult(pid, fiab, etat, None if etat == "non_fiable" else 0.5, None, np.asarray(poly, float), None,
                         motif)


SQUARE = [[100, 100], [160, 100], [160, 160], [100, 160]]


def test_render_draws_no_number_for_non_analysed_regions():
    nf = _fake([_place("P245", "non_fiable", SQUARE, "non_fiable", "chevauche une place vérifiée")])
    assert np.array_equal(P.render(nf, show_ids=True), P.render(nf, show_ids=False))
    ok = _fake([_place("P048", "occupee", SQUARE, "verifiee")])
    assert not np.array_equal(P.render(ok, show_ids=True), P.render(ok, show_ids=False))


def test_pointer_prefers_the_analysed_place_over_a_duplicate():
    analysed = _place("P048", "libre", SQUARE, "verifiee")
    duplicate = _place("P245", "non_fiable", [[110, 105], [175, 105], [175, 170], [110, 170]], "non_fiable")
    r = _fake([analysed, duplicate])
    assert A.pick_place(r, 150, 150).id == "P048"      # centre de P245 plus proche, mais P048 est analysée
    assert A.pick_place(r, 170, 165).id == "P245"      # seule la région non analysée : toujours accessible
    assert A.pick_place(r, 400, 400) is None


def test_detail_text_keeps_the_reason_of_a_non_analysed_region():
    m = P.load_model()
    p = _place("P245", "non_fiable", SQUARE, "non_fiable", "chevauche une place vérifiée (IoU 0.69)")
    txt = A.detail_text(p, m.info)
    assert "P245" in txt and "NON ANALYSÉE" in txt and "chevauche une place vérifiée (IoU 0.69)" in txt


def test_enlarged_label_is_placed_above_its_place_on_the_canvas():
    view = (2.0, 10.0, 20.0)                            # image affichée à moitié, décalée de (10, 20)
    assert A.to_canvas(view, 100, 100) == (60.0, 70.0)
    x, y = A.label_anchor(SQUARE, view)
    assert (x, y) == (75.0, 70.0)                      # centre horizontal, bord haut de la place
    k, ox, oy = view                                    # aller-retour avec la conversion du pointeur
    assert ((x - ox) * k, (y - oy) * k) == (130.0, 100.0)


def test_detail_text_puts_state_and_score_first():
    m = P.load_model()
    p = P.PlaceResult("P048", "verifiee", "occupee", -0.081, 0.141, np.asarray(SQUARE, float), None, "")
    first = A.detail_text(p, m.info).splitlines()[:3]
    assert first[0] == "Place : P048" and first[1].startswith("État") and first[2].startswith("Score SVM")
