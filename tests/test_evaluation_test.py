"""Calculs statistiques de l'évaluation Test (données synthétiques : aucune donnée Test n'est lue)."""
import numpy as np

from smartparking import evaluation_test as E


def test_counts_treat_uncertain_as_error():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0, -1, 1, -1, 0])
    assert E.counts(y, p).tolist() == [1, 1, 2, 1]          # VN, FP, FN, VP
    m = E.full_metrics(y, p)
    assert m["incertaines"] == 2 and m["accuracy"] == 2 / 5


def test_metrics_from_counts_match_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 500), rng.integers(0, 2, 500)
    acc, f1 = E.from_counts(E.counts(y, p))
    m = E.full_metrics(y, p)
    assert abs(acc - m["accuracy"]) < 1e-12 and abs(f1 - m["f1_macro"]) < 1e-12


def test_bootstrap_by_date_is_reproducible_and_paired():
    rng = np.random.default_rng(1)
    dates = np.repeat(np.array(["d1", "d2", "d3", "d4"]), 50)
    y = rng.integers(0, 2, 200)
    preds = {"V1": np.where(rng.random(200) < 0.9, y, 1 - y), "V2": y.copy(), "V3": y.copy()}
    a, b = E.bootstrap_by_date(y, preds, dates), E.bootstrap_by_date(y, preds, dates)
    assert a == b
    assert a["resultats"]["V3"]["accuracy_ic95"] == [1.0, 1.0]
    assert a["resultats"]["V3-V2"]["diff_accuracy_ic95"] == [0.0, 0.0]
    lo, hi = a["resultats"]["V3-V1"]["diff_accuracy_ic95"]
    assert 0 < lo <= hi


def test_test_files_only_keeps_test_dates(tmp_path):
    for d in ("2012-09-18", "2012-09-20"):
        (tmp_path / "Sunny" / d).mkdir(parents=True)
        (tmp_path / "Sunny" / d / f"{d}_10_00_00.jpg").write_bytes(b"")
        (tmp_path / "Sunny" / d / f"{d}_10_00_00.xml").write_text("<x/>")
    (tmp_path / "Sunny" / "2012-09-18" / "2012-09-18_11_00_00.jpg").write_bytes(b"")
    rows, missing = E.test_files(tmp_path, tmp_path)
    assert [r[0] for r in rows] == ["2012-09-18_10_00_00"] and rows[0][3] == "Sunny"
    assert missing == ["2012-09-18_11_00_00"]
