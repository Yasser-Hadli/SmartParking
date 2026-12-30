import json
import zipfile
from types import SimpleNamespace

import numpy as np

from smartparking import app_premium as A, pipeline_v3 as P


def result(state):
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    polygon = np.array([[1, 1], [20, 1], [20, 20], [1, 20]], dtype=float)
    places = [P.PlaceResult("P001", "verifiee", "libre", -.7, None, polygon, None)] if state == "analysee" else []
    return P.Analyse(state, None if places else "cadrage", "résultat" if places else "caméra incompatible",
                     [], {}, {}, places, {"total": 1200}, image)


def test_history_persists_real_counts_and_exports(tmp_path):
    analysis = result("analysee")
    record = A.make_record(analysis, "photo.jpg", analysis.image, tmp_path)
    assert record["comptes"]["libre"] == 1
    assert record["comptes"]["occupee"] == 0
    assert record["temps_ms"] == 1200
    A.write_history([record], tmp_path)
    assert A.load_history(tmp_path) == [record]
    dest = tmp_path / "export.zip"
    A.export_record(record, dest, tmp_path)
    with zipfile.ZipFile(dest) as archive:
        assert json.loads(archive.read("analyse.json"))["comptes"]["libre"] == 1
        assert record["image_resultat"] in archive.namelist()


def test_refused_analysis_has_no_counts_or_annotated_image(tmp_path):
    analysis = result("rejetee")
    record = A.make_record(analysis, "autre_vue.jpg", analysis.image, tmp_path)
    assert record["comptes"] is None
    assert record["image_resultat"] is None
    assert record["etape_refus"] == "cadrage"
    assert (tmp_path / record["miniature"]).is_file()


def test_performance_is_sourced_from_existing_evaluation():
    metrics = A.performance_data()
    assert metrics["matrice"] == [[170, 12], [2, 180]]
    assert metrics["images_acceptees"] == 13
    assert len(A.descriptor_data()) == 3


def test_import_and_demo_selection_call_the_real_image_path(tmp_path, monkeypatch):
    image = tmp_path / "vue.jpg"
    chosen = []
    app = SimpleNamespace(demo_files=[image], set_image=chosen.append)
    A.SmartParkingApp.select_demo(app, "vue.jpg")
    monkeypatch.setattr(A.filedialog, "askopenfilename", lambda **kwargs: str(image))
    A.SmartParkingApp.import_image(app)
    assert chosen == [image, image]


def test_export_button_dispatches_and_reports_success(tmp_path, monkeypatch):
    target = tmp_path / "analyse.zip"
    exported, messages = [], []
    monkeypatch.setattr(A.filedialog, "asksaveasfilename", lambda **kwargs: str(target))
    monkeypatch.setattr(A, "export_record", lambda record, path: exported.append((record, path)))
    monkeypatch.setattr(A.messagebox, "showinfo", lambda *args: messages.append(args))
    record = {"id": "123"}
    A.SmartParkingApp.export_history(None, record)
    assert exported == [(record, target)]
    assert messages


def test_advanced_modes_open_legacy_interface(monkeypatch):
    calls = []
    monkeypatch.setattr(A.subprocess, "Popen", lambda args, **kwargs: calls.append((args, kwargs)))
    A.SmartParkingApp.advanced(None)
    assert "smartparking.app_smartparking import run_app" in calls[0][0][2]
