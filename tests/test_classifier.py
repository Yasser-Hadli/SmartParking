import joblib
import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from smartparking.classifier import (
    check_split, load_pipeline, make_pipeline, metrics, predict, select_best,
)
from smartparking.features import extract_features, feature_dim


def _toy(n=80, d=12, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2), dtype=np.int64)
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[:, 0] += 3 * y
    return X, y


@pytest.fixture(scope="module")
def fitted():
    X, y = _toy()
    return make_pipeline(1e-2).fit(X, y), X, y


def test_pipeline_scaler_before_svm():
    steps = list(make_pipeline(1.0).named_steps.values())
    assert isinstance(steps[0], StandardScaler) and isinstance(steps[1], LinearSVC)


def test_predict_returns_binary_int64(fitted):
    pipe, X, _ = fitted
    y = predict(pipe, X)
    assert y.dtype == np.int64 and y.shape == (len(X),) and set(np.unique(y)) <= {0, 1}


@pytest.mark.parametrize("bad", [
    np.zeros((5, 11), np.float32),          # mauvaise dimension
    np.zeros(12, np.float32),               # non 2D
    np.full((3, 12), np.nan, np.float32),   # NaN
    np.full((3, 12), np.inf, np.float32),   # Inf
])
def test_predict_rejects_invalid(fitted, bad):
    with pytest.raises(ValueError):
        predict(fitted[0], bad)


def test_dump_reload_identical(fitted, tmp_path):
    pipe, X, _ = fitted
    path = tmp_path / "svm_pipeline.joblib"
    joblib.dump(pipe, path)
    np.testing.assert_array_equal(predict(load_pipeline(path), X), predict(pipe, X))


def test_load_pipeline_rejects_other_objects(tmp_path):
    path = tmp_path / "autre.joblib"
    joblib.dump({"pas": "un pipeline"}, path)
    with pytest.raises(ValueError):
        load_pipeline(path)


@pytest.mark.parametrize("mode", ["hog", "lbp", "hog_lbp"])
def test_compatible_with_extract_features(mode):
    rng = np.random.default_rng(1)
    crops = [rng.integers(0, 256, (96, 96, 3), dtype=np.uint8) for _ in range(6)]
    X = extract_features(crops, mode=mode)
    y = np.array([0, 1] * 3, dtype=np.int64)
    pipe = make_pipeline(1e-2).fit(X, y)
    assert pipe.n_features_in_ == feature_dim(mode)
    assert predict(pipe, X).shape == (6,)


def test_check_split_and_metrics_orientation():
    X, y = _toy(10, 4)
    check_split(X, y, list(range(10)), "ok", 4)
    with pytest.raises(ValueError):
        check_split(X.astype(np.float64), y, list(range(10)), "dtype")
    with pytest.raises(ValueError):
        check_split(X, y + 2, list(range(10)), "labels")
    m = metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))
    assert m["matrice_confusion"] == [[1, 1], [1, 1]]
    m = metrics(np.array([0, 0, 0, 1]), np.array([1, 0, 0, 1]))
    assert (m["TN"], m["FP"], m["FN"], m["TP"]) == (2, 1, 0, 1)


def test_select_best_tie_breaks_on_dimension():
    base = dict(valid=dict(f1_macro=0.9, accuracy=0.9), inference_ms_par_image=0.01, C=1e-3)
    rows = [dict(base, mode="hog_lbp", dimension=4366), dict(base, mode="hog", dimension=4356)]
    assert select_best(rows)["mode"] == "hog"
