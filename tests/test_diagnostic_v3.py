import csv
from types import SimpleNamespace

import cv2
import numpy as np

from smartparking import diagnostic_v3 as diagnostic


def test_diagnostic_exports_disabled_reason_and_keeps_rejected_image(tmp_path, monkeypatch):
    image = tmp_path / "image.png"
    cv2.imwrite(str(image), np.zeros((20, 20, 3), dtype=np.uint8))
    disabled = SimpleNamespace(id="P101", fiabilite="non_fiable", etat="non_fiable",
                               score=None, signal_fond=None, motif="géométrie douteuse")
    result = SimpleNamespace(statut="analysee", places=[disabled])
    monkeypatch.setattr(diagnostic.P, "load_model", lambda: object())
    monkeypatch.setattr(diagnostic.P, "analyse", lambda image, model: result)
    monkeypatch.setattr(diagnostic.P, "report", lambda result, source: {"source": source})
    monkeypatch.setattr(diagnostic.P, "render", lambda result, **kwargs: np.zeros((20, 20, 3), np.uint8))
    output = tmp_path / "output"
    diagnostic.run([image, tmp_path / "missing.png"], output)
    with (output / "regions.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["id"] == "P101"
    assert rows[0]["motif"] == "géométrie douteuse"
    assert rows[0]["priorite"] == "1_non_analysee"
    assert (output / "image_regions.png").exists()
    assert 'illisible' in (output / "analyses.json").read_text(encoding="utf-8")
