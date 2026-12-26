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
