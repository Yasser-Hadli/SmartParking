"""Contrôle du biais géométrique des boîtes (Train -> Validation, Test jamais lu).

Questions :
1. Quelle accuracy obtient-on avec la seule forme de la boîte (bbox_w, bbox_h, h/w) ?
2. Les ratios h/w du manifeste ressemblent-ils à ceux des régions fixes de démonstration ?
3. Ajouter ces 3 nombres aux descripteurs de référence reproduit-il le gain du padding ?

Exemple :
    python -m smartparking.controle_biais_geometrique --output docs/figures/etude_comparative
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from smartparking.etude_comparative import C_GRID, SEED
from smartparking.feature_dataset import DEFAULT_MANIFEST_PATH, build_split_features

SPLITS = ("train", "valid")  # le split "test" n'est jamais lu


def read_geometry(manifest: Path) -> dict[str, dict[str, np.ndarray]]:
    out = {s: {"w": [], "h": [], "y": []} for s in SPLITS}
    with manifest.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["split"] not in SPLITS:
                continue
            d = out[row["split"]]
            d["w"].append(float(row["bbox_w"]))
            d["h"].append(float(row["bbox_h"]))
            d["y"].append(int(row["label"]))
    return {s: {k: np.asarray(v) for k, v in d.items()} for s, d in out.items()}


def geo_matrix(d: dict[str, np.ndarray]) -> np.ndarray:
    return np.column_stack([d["w"], d["h"], d["h"] / d["w"]])


def describe(values: np.ndarray) -> dict[str, float]:
    q = np.percentile(values, [5, 25, 50, 75, 95])
    return dict(n=int(values.size), moyenne=round(float(values.mean()), 3), ecart_type=round(float(values.std()), 3),
                min=round(float(values.min()), 3), p5=round(float(q[0]), 3), p25=round(float(q[1]), 3),
                mediane=round(float(q[2]), 3), p75=round(float(q[3]), 3), p95=round(float(q[4]), 3),
                max=round(float(values.max()), 3))


def best_linear_svc(x_tr, y_tr, x_va, y_va):
    scaler = StandardScaler().fit(x_tr)
    best = None
    for c in C_GRID:
        clf = LinearSVC(C=c, dual="auto", max_iter=20000, random_state=SEED).fit(scaler.transform(x_tr), y_tr)
        acc = accuracy_score(y_va, clf.predict(scaler.transform(x_va)))
        if best is None or acc > best[0]:
            best = (acc, c)
    return dict(accuracy=round(best[0] * 100, 2), C=best[1], C_en_borne=best[1] in (C_GRID[0], C_GRID[-1]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    ap.add_argument("--config", type=Path, default=Path("configs/parking_auto.json"))
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    geo = read_geometry(args.manifest)
    tr, va = geo["train"], geo["valid"]
    g_tr, g_va = geo_matrix(tr), geo_matrix(va)

    # 1. Forme seule.
    forme_svc = best_linear_svc(g_tr, tr["y"], g_va, va["y"])
    hgb = HistGradientBoostingClassifier(random_state=SEED).fit(g_tr, tr["y"])
    forme_hgb = round(accuracy_score(va["y"], hgb.predict(g_va)) * 100, 2)

    # 2. Distributions des ratios h/w et des tailles.
    all_w = np.concatenate([tr["w"], va["w"]])
    all_h = np.concatenate([tr["h"], va["h"]])
    all_y = np.concatenate([tr["y"], va["y"]])
    ratio = all_h / all_w
    regions = json.loads(args.config.read_text(encoding="utf-8"))["regions"]
    rect = [r for r in regions if r.get("type") == "rectangle"]
    cfg_w = np.array([r["width"] for r in rect], dtype=float)
    cfg_h = np.array([r["height"] for r in rect], dtype=float)
    max_side = np.maximum(all_w, all_h)
    stats = dict(
        boites_train_valid=dict(
            bbox_w=describe(all_w), bbox_h=describe(all_h), ratio_h_w=describe(ratio),
            ratio_h_w_libre_0=describe(ratio[all_y == 0]), ratio_h_w_occupee_1=describe(ratio[all_y == 1]),
            bbox_w_libre_0=describe(all_w[all_y == 0]), bbox_w_occupee_1=describe(all_w[all_y == 1]),
            bbox_h_libre_0=describe(all_h[all_y == 0]), bbox_h_occupee_1=describe(all_h[all_y == 1]),
            pourcentage_max_cote_inferieur_ou_egal={str(t): round(float((max_side <= t).mean() * 100), 2)
                                                    for t in (32, 48, 64, 96, 128)},
        ),
        regions_parking_auto=dict(n=len(rect), width=describe(cfg_w), height=describe(cfg_h),
                                  ratio_h_w=describe(cfg_h / cfg_w)),
    )

    # 3. Descripteurs de référence (features.py, inchangé) avec ou sans les 3 nombres géométriques.
    x_tr, y_tr, _ = build_split_features(args.manifest, split="train", mode="hog_lbp")
    x_va, y_va, _ = build_split_features(args.manifest, split="valid", mode="hog_lbp")
    assert np.array_equal(y_tr, tr["y"]) and np.array_equal(y_va, va["y"]), "ordre manifeste incohérent"
    ref = best_linear_svc(x_tr, y_tr, x_va, y_va)
    ref_geo = best_linear_svc(np.hstack([x_tr, g_tr]), y_tr, np.hstack([x_va, g_va]), y_va)

    result = dict(
        protocole=dict(splits_lus=list(SPLITS), test_lu=False, seed=SEED, C_grid=C_GRID,
                       n_train=int(y_tr.size), n_valid=int(y_va.size)),
        forme_seule=dict(linear_svc=forme_svc, hist_gradient_boosting_accuracy=forme_hgb),
        reference_hog_lbp=ref,
        reference_hog_lbp_plus_geometrie=ref_geo,
        distributions=stats,
    )
    (args.output / "biais_geometrique.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "distributions"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
