"""Classification libre/occupée : StandardScaler + LinearSVC sur les descripteurs HOG/LBP.

Procédure (dossier de transmission, p. 11-14) :
1. Train sert à ajuster le pipeline complet (normaliseur compris) ; Validation sert à
   comparer les modes 'hog', 'lbp', 'hog_lbp' et à choisir C.
2. La configuration retenue est gelée : pipeline entraîné sur Train seul, enregistré sur
   disque avec son empreinte SHA-256, puis model_info.json écrit AVANT toute lecture de Test.
3. Test est lu une seule fois, par le pipeline rechargé depuis le disque. Une seconde
   évaluation est refusée si model_info.json contient déjà des métriques Test.

Exemple :
    python -m smartparking.classifier --models models --figures docs/figures
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import cv2
import joblib
import numpy as np
import sklearn
import skimage
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from smartparking import features as F
from smartparking.feature_dataset import DEFAULT_MANIFEST_PATH, build_split_features, load_manifest

SEED = 20261225
MODES: tuple[str, ...] = ("hog", "lbp", "hog_lbp")
C_GRID: tuple[float, ...] = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
MAX_ITER = 20000
SPLITS = ("train", "valid", "test")


# ------------------------------------------------------------------ pipeline / API
def make_pipeline(c: float) -> Pipeline:
    """Normaliseur puis SVM linéaire ; le normaliseur n'est ajusté que par fit (Train)."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("svm", LinearSVC(C=c, dual="auto", max_iter=MAX_ITER, random_state=SEED)),
    ])


def load_pipeline(path: Path | str) -> Pipeline:
    """Recharge un pipeline joblib. joblib exécute du code au chargement : fichiers de confiance seulement."""
    pipe = joblib.load(Path(path))
    if not isinstance(pipe, Pipeline) or list(pipe.named_steps) != ["scale", "svm"]:
        raise ValueError("Le fichier ne contient pas le pipeline StandardScaler + LinearSVC attendu.")
    return pipe


def predict(pipeline: Pipeline, X: np.ndarray) -> np.ndarray:
    """Prédit 0 (libre) ou 1 (occupée) ; retourne un tableau 1D int64."""
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"X doit être 2D (N, D), reçu ndim={X.ndim}.")
    expected = int(pipeline.n_features_in_)
    if X.shape[1] != expected:
        raise ValueError(f"Dimension attendue {expected}, reçu {X.shape[1]}.")
    if not np.issubdtype(X.dtype, np.number) or not np.all(np.isfinite(X)):
        raise ValueError("X contient des valeurs non numériques ou non finies (NaN/Inf).")
    y = np.asarray(pipeline.predict(X.astype(np.float32, copy=False)), dtype=np.int64).ravel()
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Le modèle a produit une classe hors de {0, 1}.")
    return y


# ------------------------------------------------------------------ contrôles
def check_split(X: np.ndarray, y: np.ndarray, indices: Sequence[int], name: str, dim: int | None = None) -> None:
    if X.ndim != 2 or X.dtype != np.float32:
        raise ValueError(f"{name} : X doit être 2D float32, reçu {X.ndim}D {X.dtype}.")
    if not (len(X) == len(y) == len(indices)) or len(X) == 0:
        raise ValueError(f"{name} : tailles incohérentes X={len(X)} y={len(y)} indices={len(indices)}.")
    if dim is not None and X.shape[1] != dim:
        raise ValueError(f"{name} : dimension {X.shape[1]} au lieu de {dim}.")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{name} : valeurs non finies.")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError(f"{name} : labels hors de {{0, 1}}.")
    if len(set(indices)) != len(indices):
        raise ValueError(f"{name} : indices du manifeste dupliqués.")


def check_no_leakage(manifest: Path | str = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Vérifie, sur les métadonnées seulement, que dates et images source sont propres à un split.

    Les ID COCO sont locaux au split Roboflow d'origine : l'image source est identifiée par
    (original_split, source_image_id). Le recouvrement de source_image_id brut est rapporté
    à titre informatif, il n'est pas une fuite.
    """
    manifest = Path(manifest)
    dates = {s: {r.capture_date for r in load_manifest(manifest, split=s)} for s in SPLITS}
    sources: dict[str, set] = {s: set() for s in SPLITS}
    raw_ids: dict[str, set] = {s: set() for s in SPLITS}
    with manifest.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            sources[row["split"]].add((row["original_split"], row["source_image_id"]))
            raw_ids[row["split"]].add(row["source_image_id"])
    report: dict[str, Any] = {}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            report[f"dates_{a}_{b}"] = len(dates[a] & dates[b])
            report[f"images_source_{a}_{b}"] = len(sources[a] & sources[b])
            report[f"source_image_id_brut_{a}_{b}_informatif"] = len(raw_ids[a] & raw_ids[b])
    if any(v for k, v in report.items() if not k.endswith("_informatif")):
        raise ValueError(f"Fuite entre splits détectée : {report}")
    report["dates_par_split"] = {s: len(dates[s]) for s in SPLITS}
    return report


# ------------------------------------------------------------------ mesures
def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])  # lignes = vérité, colonnes = prédiction
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return dict(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision_1=float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        recall_1=float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        f1_0=float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        f1_1=float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        f1_macro=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        matrice_confusion=[[tn, fp], [fn, tp]], TN=tn, FP=fp, FN=fn, TP=tp, n=int(len(y_true)),
    )


def timed_predict(pipe: Pipeline, X: np.ndarray, repeats: int = 5) -> tuple[np.ndarray, float]:
    """Prédiction après une passe de chauffe ; temps = minimum de `repeats` passes (s)."""
    predict(pipe, X[: min(len(X), 64)])
    best, y = float("inf"), None
    for _ in range(repeats):
        t0 = time.perf_counter()
        y = predict(pipe, X)
        best = min(best, time.perf_counter() - t0)
    return y, best


def fit_logged(pipe: Pipeline, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        t0 = time.perf_counter()
        pipe.fit(X, y)
        fit_s = time.perf_counter() - t0
    conv = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    n_iter = int(np.max(pipe.named_steps["svm"].n_iter_))
    return dict(fit_s=fit_s, n_iter=n_iter, convergence_warning=bool(conv), converge=not conv and n_iter < MAX_ITER)


def cv_groupkfold(X: np.ndarray, y: np.ndarray, groups: np.ndarray, c: float, n_splits: int = 5) -> dict[str, Any]:
    """Validation croisée interne à Train, plis groupés par date ; pipeline complet ajusté dans chaque pli."""
    accs, f1s, folds = [], [], []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups)):
        pipe = make_pipeline(c)
        log = fit_logged(pipe, X[tr], y[tr])
        pred = pipe.predict(X[te])
        acc, f1m = accuracy_score(y[te], pred), f1_score(y[te], pred, average="macro")
        accs.append(acc); f1s.append(f1m)
        folds.append(dict(pli=k, n_train=int(len(tr)), n_test=int(len(te)), dates_test=int(len(set(groups[te]))),
                          accuracy=float(acc), f1_macro=float(f1m), converge=log["converge"]))
    return dict(n_splits=n_splits, groupes="capture_date", accuracy_moyenne=float(np.mean(accs)),
                accuracy_ecart_type=float(np.std(accs)), f1_macro_moyenne=float(np.mean(f1s)),
                f1_macro_ecart_type=float(np.std(f1s)), plis=folds)


def select_best(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Règle fixée avant Test : F1 macro Validation max, puis accuracy, puis plus petite dimension,
    puis inférence la plus rapide, puis C le plus petit (régularisation la plus forte)."""
    return sorted(rows, key=lambda r: (-r["valid"]["f1_macro"], -r["valid"]["accuracy"], r["dimension"],
                                       r["inference_ms_par_image"], r["C"]))[0]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def versions() -> dict[str, str]:
    return dict(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
                scikit_image=skimage.__version__, scikit_learn=sklearn.__version__, joblib=joblib.__version__)


def feature_params() -> dict[str, Any]:
    return dict(entree=list(F.EXPECTED_SHAPE), hog=dict(orientations=F.HOG_ORIENTATIONS,
                pixels_per_cell=list(F.HOG_PIXELS_PER_CELL), cells_per_block=list(F.HOG_CELLS_PER_BLOCK),
                block_norm=F.HOG_BLOCK_NORM, transform_sqrt=F.HOG_TRANSFORM_SQRT),
                lbp=dict(P=F.LBP_P, R=F.LBP_R, method=F.LBP_METHOD, bins=F.LBP_BINS))


# ------------------------------------------------------------------ figures (OpenCV, sans dépendance)
def _hex_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


SERIES = {"hog": _hex_bgr("#257de0"), "lbp": _hex_bgr("#f47230"), "hog_lbp": _hex_bgr("#00b894")}
INK, INK2, GRID = _hex_bgr("#191919"), _hex_bgr("#666666"), _hex_bgr("#e6e6e6")


def _text(img, s, org, scale=0.5, color=INK, thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def plot_validation_curves(rows: list[dict[str, Any]], out: Path) -> None:
    """Deux panneaux (accuracy, F1 macro) en % sur Validation, C en échelle log."""
    W, H, pad_l, pad_r, pad_t, pad_b = 620, 420, 70, 90, 60, 60
    logc = np.log10(C_GRID)
    vals = [r["valid"][m] * 100 for r in rows for m in ("accuracy", "f1_macro")]
    lo, hi = np.floor(min(vals) / 5) * 5, 100.0
    panels = []
    for metric, title in (("accuracy", "Accuracy Validation (%)"), ("f1_macro", "F1 macro Validation (%)")):
        img = np.full((H, W, 3), 255, np.uint8)
        x = lambda lc: int(pad_l + (lc - logc[0]) / (logc[-1] - logc[0]) * (W - pad_l - pad_r))
        y = lambda v: int(H - pad_b - (v - lo) / (hi - lo) * (H - pad_t - pad_b))
        for t in np.arange(lo, hi + 0.1, 5):
            cv2.line(img, (pad_l, y(t)), (W - pad_r, y(t)), GRID, 1)
            _text(img, f"{t:.0f}", (pad_l - 32, y(t) + 5), 0.42, INK2)
        for lc in logc:
            _text(img, f"1e{int(round(lc))}" if lc < 0 else f"{10 ** lc:g}", (x(lc) - 14, H - pad_b + 20), 0.38, INK2)
        _text(img, "C (echelle log)", (W // 2 - 50, H - 15), 0.45, INK2)
        _text(img, title, (pad_l, 30), 0.6, INK, 1)
        ends = []
        for mode in MODES:
            pts = [(x(np.log10(r["C"])), y(r["valid"][metric] * 100)) for r in rows if r["mode"] == mode]
            pts.sort()
            cv2.polylines(img, [np.array(pts, np.int32)], False, SERIES[mode], 2, cv2.LINE_AA)
            for p in pts:
                cv2.circle(img, p, 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, p, 4, SERIES[mode], -1, cv2.LINE_AA)
            ends.append([pts[-1][1], mode])
        ends.sort()
        for k in range(1, len(ends)):  # écarte les étiquettes directes qui se chevauchent
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + 16)
        for yy, mode in ends:
            _text(img, mode, (W - pad_r + 8, yy + 5), 0.45, INK)
            cv2.line(img, (W - pad_r + 2, yy), (W - pad_r + 6, yy), SERIES[mode], 2)
        panels.append(img)
    legend = np.full((34, W * 2, 3), 255, np.uint8)
    for k, mode in enumerate(MODES):
        cv2.line(legend, (20 + k * 140, 17), (44 + k * 140, 17), SERIES[mode], 2, cv2.LINE_AA)
        _text(legend, mode, (50 + k * 140, 22), 0.5, INK)
    cv2.imwrite(str(out), np.vstack([legend, np.hstack(panels)]))


def plot_confusion(cm: list[list[int]], out: Path, title: str) -> None:
    """Lignes = vérité, colonnes = prédiction ; rampe bleue séquentielle, valeurs écrites dans chaque case."""
    ramp = [_hex_bgr(h) for h in ("#eaf2fc", "#b9d4f5", "#7fb0ec", "#257de0", "#1a5aa3")]
    cell, x0, y0 = 150, 170, 120
    img = np.full((y0 + 2 * cell + 20, x0 + 2 * cell + 20, 3), 255, np.uint8)
    arr = np.array(cm, dtype=float)
    total = arr.sum()
    names = ["0 libre", "1 occupee"]
    for i in range(2):
        for j in range(2):
            level = min(4, int(arr[i, j] / arr.max() * 4.999)) if arr.max() else 0
            p1 = (x0 + j * cell + 1, y0 + i * cell + 1)
            p2 = (x0 + (j + 1) * cell - 1, y0 + (i + 1) * cell - 1)
            cv2.rectangle(img, p1, p2, ramp[level], -1)
            ink = (255, 255, 255) if level >= 3 else INK
            tag = [["TN", "FP"], ["FN", "TP"]][i][j]
            _text(img, f"{tag} = {int(arr[i, j])}", (p1[0] + 22, p1[1] + 70), 0.65, ink, 2)
            _text(img, f"{arr[i, j] / total * 100:.1f} %", (p1[0] + 40, p1[1] + 100), 0.5, ink)
        _text(img, names[i], (20, y0 + i * cell + cell // 2 + 5), 0.55, INK)
        _text(img, names[i], (x0 + i * cell + 30, y0 - 12), 0.55, INK)
    _text(img, "Prediction", (x0 + cell - 45, y0 - 42), 0.55, INK2)
    _text(img, "Verite", (20, y0 - 12), 0.55, INK2)
    _text(img, title, (20, 30), 0.6, INK)
    cv2.imwrite(str(out), img)


# ------------------------------------------------------------------ procédure complète
def select_on_validation(manifest: Path) -> dict[str, Any]:
    """Phase 1 : Train/Validation uniquement. Ne lit jamais Test."""
    leakage = check_no_leakage(manifest)
    train_rows = load_manifest(manifest, split="train")
    data: dict[str, tuple] = {}
    rows: list[dict[str, Any]] = []
    baseline = None
    for mode in MODES:
        X_tr, y_tr, i_tr = build_split_features(manifest, split="train", mode=mode)
        X_va, y_va, i_va = build_split_features(manifest, split="valid", mode=mode)
        dim = F.feature_dim(mode)
        check_split(X_tr, y_tr, i_tr, f"train/{mode}", dim)
        check_split(X_va, y_va, i_va, f"valid/{mode}", dim)
        data[mode] = (X_tr, y_tr, X_va, y_va)
        if baseline is None:
            dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
            baseline = metrics(y_va, dummy.predict(X_va))
        for c in C_GRID:
            pipe = make_pipeline(c)
            log = fit_logged(pipe, X_tr, y_tr)
            pred, inf_s = timed_predict(pipe, X_va)
            rows.append(dict(mode=mode, C=c, dimension=dim, **log, inference_s=inf_s,
                             inference_ms_par_image=inf_s / len(X_va) * 1000, valid=metrics(y_va, pred)))
            r = rows[-1]
            print(f"{mode:<8} C={c:<8g} acc={r['valid']['accuracy']*100:6.2f}  f1m={r['valid']['f1_macro']*100:6.2f}  "
                  f"iter={r['n_iter']:<6d} conv={r['converge']}  fit={r['fit_s']:.1f}s", flush=True)
    best = select_best(rows)
    best["C_en_borne"] = best["C"] in (C_GRID[0], C_GRID[-1])
    best_par_mode = {m: select_best([r for r in rows if r["mode"] == m]) for m in MODES}
    X_tr, y_tr, _, _ = data[best["mode"]]
    groups = np.array([r.capture_date for r in train_rows])
    cv = cv_groupkfold(X_tr, y_tr, groups, best["C"])
    return dict(leakage=leakage, baseline_valid=baseline, grille=rows, meilleur=best,
                meilleur_par_mode={m: dict(C=r["C"], valid=r["valid"], C_en_borne=r["C"] in (C_GRID[0], C_GRID[-1]))
                                   for m, r in best_par_mode.items()},
                cv_train_groupkfold=cv, data=data)


def train_and_evaluate(manifest: Path | str = DEFAULT_MANIFEST_PATH, models_dir: Path | str = "models",
                       figures_dir: Path | str = "docs/figures", evaluate_test: bool = True) -> dict[str, Any]:
    """Sélection sur Validation, gel du pipeline (Train seul), puis évaluation unique sur Test."""
    manifest, models_dir, figures_dir = Path(manifest), Path(models_dir), Path(figures_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    pipe_path, info_path = models_dir / "svm_pipeline.joblib", models_dir / "model_info.json"
    if info_path.exists() and "test" in json.loads(info_path.read_text(encoding="utf-8")):
        raise RuntimeError(f"{info_path} contient déjà une évaluation Test : refus d'une seconde évaluation.")

    sel = select_on_validation(manifest)
    best = sel["meilleur"]
    X_tr, y_tr, _, _ = sel.pop("data")[best["mode"]]

    # Gel : pipeline réentraîné sur Train seul avec (mode, C) retenus, puis écrit sur disque.
    frozen = make_pipeline(best["C"])
    frozen_log = fit_logged(frozen, X_tr, y_tr)
    joblib.dump(frozen, pipe_path)
    info = dict(
        mode=best["mode"], feature_dim=best["dimension"], C=best["C"], seed=SEED, max_iter=MAX_ITER,
        date_gel=datetime.now(timezone.utc).isoformat(timespec="seconds"), versions=versions(),
        parametres_descripteurs=feature_params(), c_grid=list(C_GRID), C_en_borne=best["C_en_borne"],
        regle_selection="F1 macro Validation max ; puis accuracy ; puis plus petite dimension ; "
                        "puis inference la plus rapide ; puis C le plus petit",
        convergence=dict(n_iter=frozen_log["n_iter"], convergence_warning=frozen_log["convergence_warning"],
                         converge=frozen_log["converge"]),
        entrainement_s=frozen_log["fit_s"], controle_fuite=sel["leakage"], baseline_valid=sel["baseline_valid"],
        validation=dict(meilleur=best["valid"], inference_ms_par_image=best["inference_ms_par_image"],
                        meilleur_par_mode=sel["meilleur_par_mode"], grille=sel["grille"]),
        cv_train_groupkfold=sel["cv_train_groupkfold"], chemin_pipeline=pipe_path.as_posix(),
        pipeline_sha256=sha256(pipe_path), pipeline_octets=pipe_path.stat().st_size,
    )
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_validation_curves(sel["grille"], figures_dir / "validation_svm_modes.png")
    print(f"Gel : mode={info['mode']} C={info['C']:g} -> {pipe_path} ({info['pipeline_octets'] / 1024:.1f} Ko)", flush=True)
    if evaluate_test:
        info = evaluate_frozen_on_test(manifest, models_dir, figures_dir)
    return info


def evaluate_frozen_on_test(manifest: Path | str, models_dir: Path | str, figures_dir: Path | str) -> dict[str, Any]:
    """Phase 3 : lecture unique de Test avec le pipeline gelé rechargé depuis le disque."""
    models_dir, figures_dir = Path(models_dir), Path(figures_dir)
    info_path = models_dir / "model_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if "test" in info:
        raise RuntimeError("Test déjà évalué pour ce modèle gelé : refus.")
    pipe_path = Path(info["chemin_pipeline"])
    if sha256(pipe_path) != info["pipeline_sha256"]:
        raise RuntimeError("Le pipeline sur disque ne correspond pas au modèle gelé (SHA-256).")
    pipe = load_pipeline(pipe_path)
    X_te, y_te, i_te = build_split_features(manifest, split="test", mode=info["mode"])
    check_split(X_te, y_te, i_te, f"test/{info['mode']}", info["feature_dim"])
    pred, inf_s = timed_predict(pipe, X_te)
    info["test"] = dict(metrics(y_te, pred), inference_total_s=inf_s, inference_ms_par_image=inf_s / len(X_te) * 1000,
                        date_evaluation=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    y_tr = np.array([r.label for r in load_manifest(manifest, split="train")], dtype=np.int64)
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_tr), 1)), y_tr)
    info["baseline_test"] = metrics(y_te, dummy.predict(np.zeros((len(y_te), 1))).astype(np.int64))
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_confusion(info["test"]["matrice_confusion"], figures_dir / "matrice_confusion_test.png",
                   f"Test (evaluation unique) - mode {info['mode']}, C={info['C']:g}")
    t = info["test"]
    print(f"Test : acc={t['accuracy']*100:.2f}  f1_macro={t['f1_macro']*100:.2f}  CM={t['matrice_confusion']}", flush=True)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--figures", type=Path, default=Path("docs/figures"))
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--sans-test", action="store_true", help="s'arrêter après le gel, sans lire Test")
    group.add_argument("--test-seulement", action="store_true",
                       help="évaluer une seule fois Test avec le modèle déjà gelé dans --models")
    args = ap.parse_args(argv)
    if args.test_seulement:
        evaluate_frozen_on_test(args.manifest, args.models, args.figures)
    else:
        train_and_evaluate(args.manifest, args.models, args.figures, evaluate_test=not args.sans_test)


if __name__ == "__main__":
    main()
