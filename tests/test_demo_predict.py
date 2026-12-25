from pathlib import Path

import cv2
import numpy as np
import pytest

from smartparking.classifier import make_pipeline
from smartparking.demo_predict import classify_frame, render
from smartparking.features import feature_dim
from smartparking.localization import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "parking_auto.json"


@pytest.fixture(scope="module")
def setup():
    config = load_config(CONFIG)
    reference = cv2.imread(str(ROOT / "demo_images" / config.reference_image), cv2.IMREAD_COLOR)
    assert reference is not None
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, feature_dim("hog"))).astype(np.float32)
    pipe = make_pipeline(1e-2).fit(X, np.array([0, 1] * 10))  # modèle factice : teste l'intégration seulement
    return config, reference, pipe


def test_accepted_view_gives_one_label_per_region(setup):
    config, reference, pipe = setup
    res = classify_frame(reference, reference.copy(), config, pipe, "hog")
    assert res["total"] == len(config.regions) == res["libres"] + res["occupees"]
    assert [s.id for s in res["spots"]] == [r.id for r in config.regions]
    assert {s.label for s in res["spots"]} <= {0, 1}
    img = render(reference, res["spots"], res)
    assert img.shape[1] == reference.shape[1] and img.shape[0] > reference.shape[0]
    with_model = render(reference, res["spots"], res, "SVM lineaire, mode hog, C=0.01")
    assert with_model.shape[0] > img.shape[0]  # ligne « Modele : ... » ajoutée au bandeau


def test_shifted_view_is_rejected(setup):
    config, reference, pipe = setup
    shifted = np.roll(reference, 25, axis=1)
    with pytest.raises(ValueError):
        classify_frame(reference, shifted, config, pipe, "hog")


def _fake_models(tmp_path, pipe):
    import json
    import joblib
    models = tmp_path / "models"
    models.mkdir()
    joblib.dump(pipe, models / "svm_pipeline.joblib")
    (models / "model_info.json").write_text(json.dumps({"mode": "hog", "C": 0.01}), encoding="utf-8")
    return models


def test_run_rejects_shifted_view_by_default(setup, tmp_path):
    from smartparking.demo_predict import run
    _, reference, pipe = setup
    shifted = tmp_path / "decalee.png"
    cv2.imwrite(str(shifted), np.roll(reference, 25, axis=1))
    report = run(ROOT / "demo_images", CONFIG, [shifted], tmp_path / "out", _fake_models(tmp_path, pipe))
    entry = report["images"][0]
    assert report["check_view_applique"] is True
    assert entry["statut"] == "refusee" and entry["check_view_applique"] is True
    assert not list((tmp_path / "out").glob("*.png"))  # aucune image produite pour une vue refusée


def test_run_diagnostic_option_is_explicit_and_flagged(setup, tmp_path):
    from smartparking.demo_predict import run
    _, reference, pipe = setup
    shifted = tmp_path / "decalee.png"
    cv2.imwrite(str(shifted), np.roll(reference, 25, axis=1))
    report = run(ROOT / "demo_images", CONFIG, [shifted], tmp_path / "out", _fake_models(tmp_path, pipe),
                 ignorer_check_view_diagnostic=True)
    entry = report["images"][0]
    assert report["check_view_applique"] is False
    assert entry["statut"] == "diagnostic" and entry["check_view_applique"] is False
    assert entry["cadrage"]["verdict_informatif"] == "refuse"
