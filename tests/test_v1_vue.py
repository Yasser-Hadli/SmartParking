"""Vue V1 et comparaison V1 / V3 dans l'application : vrai pipeline V1, refus de cadrage, compteurs,
identifiants P001–P100, indépendance de V3, et aucune modification des fichiers originaux."""
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from smartparking import app_smartparking as A
from smartparking import pipeline_v3 as P
from smartparking import v1_vue as V
from smartparking.app_demo import read_image
from smartparking.demo_predict import classify_frame

ROOT = Path(__file__).resolve().parents[1]
DEMO = {p.name.split("_")[0]: p for p, _ in A.list_demo_images()}
EVAL = ROOT / "docs" / "figures" / "v3" / "evaluation_test.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def frozen_before():
    """Empreintes des fichiers de V1, V2 et V3 avant toute analyse de ce module."""
    files = json.loads(EVAL.read_text(encoding="utf-8"))["empreintes_avant"]
    return {f: sha(ROOT / f) for f in files if (ROOT / f).is_file()}


@pytest.fixture(scope="module")
def v1(frozen_before):
    moteur, err = V.charger_v1()
    assert err is None, err
    return moteur


@pytest.fixture(scope="module")
def v3():
    return P.load_model()


@pytest.fixture(scope="module")
def image01():
    return read_image(DEMO["01"])                 # parking presque vide : accepté par V1 et par V3


@pytest.fixture(scope="module")
def image02():
    return read_image(DEMO["02"])                 # même caméra, refusée par le contrôle de cadrage V1


@pytest.fixture(scope="module")
def r1_01(v1, image01):
    return V.analyse_v1(image01, v1)


@pytest.fixture(scope="module")
def r3_01(v3, image01):
    return P.analyse(image01, v3)


# ------------------------------------------------------------------ chargement indépendant
def test_v1_loads_alone_from_its_original_files(v1):
    assert v1.ids == [f"P{i:03d}" for i in range(1, 101)]
    assert v1.reference.shape[:2] == (640, 640)
    assert v1.info["mode"] == "hog_lbp" and v1.pipeline.n_features_in_ == v1.info["feature_dim"]


def test_v1_failure_is_reported_without_exception(tmp_path):
    moteur, err = V.charger_v1(tmp_path)              # dépôt vide : aucun fichier V1
    assert moteur is None and err.startswith("V1 indisponible")


def test_v1_refuses_a_pipeline_that_does_not_match_its_fingerprint(tmp_path):
    for rel in ("configs/parking_auto.json", "models/model_info.json"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, tmp_path / rel)
    cfg = json.loads((ROOT / "configs/parking_auto.json").read_text(encoding="utf-8"))
    ref = tmp_path / "demo_images" / cfg["reference"]["image"]
    ref.parent.mkdir(parents=True)
    shutil.copy(ROOT / "demo_images" / cfg["reference"]["image"], ref)
    (tmp_path / "models/svm_pipeline.joblib").write_bytes(b"pas le vrai pipeline")
    moteur, err = V.charger_v1(tmp_path)
    assert moteur is None and "empreinte" in err


def test_v3_mode_never_depends_on_v1():
    assert A.versions_for("v3") == ("v3",)
    assert A.mode_available("v3", has_v3=True, has_v1=False)
    assert not A.mode_available("v1", has_v3=True, has_v1=False)
    assert not A.mode_available("compare", has_v3=True, has_v1=False)
    assert A.mode_available("v1", has_v3=False, has_v1=True)
    assert A.MODES[0] == "v3"                       # V3 reste le mode par défaut


def test_v3_still_analyses_when_v1_is_unavailable(tmp_path, v3, image01):
    assert V.charger_v1(tmp_path)[0] is None
    r = P.analyse(image01, v3)
    assert r.statut == "analysee" and len(r.places) == 256


# ------------------------------------------------------------------ identifiants P001–P100
def test_v1_and_v3_identifiers_designate_the_same_places(v1, v3):
    """Chaque rectangle V1 (remis en 1280×720) recouvre d'abord la place V3 de même identifiant."""
    v3_ver = {g.id: g.polygon for g in v3.places if g.fiabilite == "verifiee"}
    assert sorted(v3_ver) == v1.ids

    def box(poly):
        return poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max()

    def iou(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    sx, sy = 1280 / 640, 720 / 640
    for r in v1.config.regions:
        x1, y1, x2, y2 = r.bbox
        rect = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
        scores = {i: iou(rect, box(p)) for i, p in v3_ver.items()}
        assert max(scores, key=scores.get) == r.id, r.id


# ------------------------------------------------------------------ vrai pipeline et compteurs
def test_v1_view_uses_the_real_v1_pipeline(v1, image01, r1_01):
    img640 = cv2.resize(image01, (640, 640), interpolation=cv2.INTER_AREA)
    direct = classify_frame(v1.reference, img640, v1.config, v1.pipeline, v1.info["mode"])
    assert {p.id: p.etat for p in r1_01.places} == {s.id: ("libre" if s.label == 0 else "occupee")
                                                    for s in direct["spots"]}


def test_v1_counters_cover_its_100_places_only(r1_01):
    assert r1_01.statut == "analysee" and not r1_01.diagnostic
    c = r1_01.compte()
    assert c["total"] == 100 and c["libre"] + c["occupee"] == 100
    s = A.summary_v1(r1_01)
    assert (s["libres"], s["occupees"]) == (str(c["libre"]), str(c["occupee"]))
    assert s["incertaines"] == s["non_fiables"] == "—" and s["total"] == 100
    assert {p.etat for p in r1_01.places} <= {"libre", "occupee"}


def test_v1_boxes_are_rescaled_for_display_only(r1_01, image01):
    p = r1_01.places[0]
    x1, y1, x2, y2 = p.bbox_640
    assert np.allclose(p.polygon[0], [x1 * 2, y1 * 1.125]) and np.allclose(p.polygon[2], [x2 * 2, y2 * 1.125])
    assert V.render_v1(r1_01).shape == image01.shape


# ------------------------------------------------------------------ refus de cadrage V1
def test_v1_framing_refusal_shows_no_prediction(v1, image02):
    r = V.analyse_v1(image02, v1)
    assert r.statut == "rejetee" and r.places == [] and r.etape_refus == "cadrage"
    assert r.message.startswith("Cadrage")
    s = A.summary_v1(r)
    assert s["libres"] == s["occupees"] == s["taux"] == "—"
    assert np.array_equal(V.render_v1(r), image02)              # aucune boîte dessinée
    with pytest.raises(ValueError):
        A.save_outputs("v1", {"v1": r}, Path("inutile.png"), None)


def test_v1_bypass_is_flagged_as_diagnostic(v1, image02):
    r = V.analyse_v1(image02, v1, contourner_cadrage=True)
    assert r.statut == "analysee" and r.diagnostic and r.cadrage["verdict"] == "refuse_contourne"
    assert "non opérationnel" in r.message


def test_v1_refuses_a_shifted_camera(v1, image01):
    shifted = cv2.warpAffine(image01, np.float32([[1, 0, 40], [0, 1, 25]]), image01.shape[1::-1])
    assert V.analyse_v1(shifted, v1).statut == "rejetee"


# ------------------------------------------------------------------ mode comparaison
def test_comparison_counts_disagreements_not_errors(r1_01, r3_01):
    cmp = V.comparer(r1_01, r3_01)
    assert cmp["comparable"] and cmp["communes"] == 100
    assert cmp["accords"] + len(cmp["desaccords"]) == cmp["comparees"]
    assert cmp["comparees"] + len(cmp["v3_incertaines"]) + len(cmp["v3_non_analysees"]) == 100
    v1 = {p.id: p.etat for p in r1_01.places}
    v3 = {p.id: p.etat for p in r3_01.places}
    assert all(v1[i] == a and v3[i] == b and a != b for i, a, b in cmp["desaccords"])
    txt = A.compare_text(cmp)
    assert "n'est pas une erreur" in txt and "erreurs" not in txt


def test_comparison_with_a_refused_version_is_not_computed(v1, v3, image02):
    r1, r3 = V.analyse_v1(image02, v1), P.analyse(image02, v3)
    assert r1.statut == "rejetee" and r3.statut == "analysee"
    assert not V.comparer(r1, r3)["comparable"]
    rows = dict((lab, (a, b)) for lab, a, b in A.compare_rows(r1, r3))
    assert rows["Cadrage"][0] == "REFUSÉE" and rows["Libres"][0] == "—"
    assert rows["Libres"][1] == str(r3.compte()["libre"])


def test_comparison_table_respects_each_version_perimeter(r1_01, r3_01):
    rows = dict((lab, (a, b)) for lab, a, b in A.compare_rows(r1_01, r3_01))
    assert rows["Périmètre"] == ("100 places (P001–P100)", "256 régions")
    assert rows["Incertaines"][0] == rows["Non analysées"][0] == "non prévu"
    assert rows["Occupées sur P001–P100"] == (str(r1_01.compte()["occupee"]),
                                              str(r3_01.compte(("verifiee",))["occupee"]))
    v1_lib = int(rows["Libres"][0]) + int(rows["Occupées"][0])
    assert v1_lib == 100


def test_place_detail_in_comparison(r1_01, r3_01, v3):
    assert "hors périmètre" in A.compare_place_text("P150", r1_01, r3_01, v3.info)
    txt = A.compare_place_text("P001", r1_01, r3_01, v3.info)
    assert txt.splitlines()[0] == "Place : P001" and ("Accord" in txt or "DÉSACCORD" in txt or "impossible" in txt)


def test_comparison_note_cites_the_common_test_only_for_these_models(v1, v3):
    note = V.performance_test(EVAL, v1.info, v3.info)
    r = json.loads(EVAL.read_text(encoding="utf-8"))["principal"]
    assert f"{100 * r['V1']['accuracy']:.2f}".replace(".", ",") in note
    assert f"{100 * r['V3']['accuracy']:.2f}".replace(".", ",") in note
    assert "non applicable" in V.performance_test(EVAL, dict(v1.info, pipeline_sha256="x"), v3.info)


def test_save_comparison_and_refuse_protected_folders(r1_01, r3_01, tmp_path):
    res = {"v1": r1_01, "v3": r3_01}
    with pytest.raises(ValueError):
        A.save_outputs("compare", res, ROOT / "models" / "x.png", None)
    js = A.save_outputs("compare", res, tmp_path / "cmp.png", "image01")
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["v1"]["version"] == "V1" and len(data["v1"]["places"]) == 100
    assert data["comparaison"]["communes"] == 100 and "pas des erreurs" in data["avertissement"]
    img = cv2.imread(str(tmp_path / "cmp.png"))
    assert img.shape[1] > 2 * 1280 and img.shape[0] == 720 + 40


# ------------------------------------------------------------------ fichiers originaux intacts
def test_no_original_model_or_configuration_is_modified(frozen_before, r1_01, r3_01, v1, v3, image02):
    V.analyse_v1(image02, v1, contourner_cadrage=True)
    after = {f: sha(ROOT / f) for f in frozen_before}
    assert after == frozen_before
    reference = json.loads(EVAL.read_text(encoding="utf-8"))["empreintes_avant"]
    # L'archive peut normaliser CRLF en LF à l'extraction. L'empreinte doit
    # correspondre exactement à l'une des deux représentations, sans autre changement.
    for f, digest in after.items():
        data = (ROOT / f).read_bytes()
        crlf_digest = (hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest()
                       if Path(f).suffix in (".json", ".csv") and b"\r\n" not in data else None)
        assert digest == reference[f] or crlf_digest == reference[f]


def test_preprocessing_notes_quote_the_frozen_parameters(v1, v3):
    """Les textes affichés sur le prétraitement citent les vrais paramètres des modèles gelés."""
    fmt = lambda c: f"{c:.0e}".replace("e-0", "e-")
    assert f"C = {fmt(v1.info['C'])}" in V.PRETRAITEMENT["V1"]
    assert f"C = {fmt(v3.info['variante']['C'])}" in V.PRETRAITEMENT["V3"]
    assert f"{v3.info['incertitude']['seuil']:+.2f}".replace("-", "−").replace(".", ",") in V.PRETRAITEMENT["V3"]
