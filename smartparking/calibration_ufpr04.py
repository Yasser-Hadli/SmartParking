"""Calcule le seuil sur les scores Validation enregistrés, jamais sur la démonstration."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from smartparking.pipeline_ufpr04 import ROOT


def calibrate(path: Path) -> dict:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if report["split"] != "valid":
        raise ValueError("La calibration exige des résultats de validation.")
    data = [(r["date"], p["score"], int(p["label"] == "occupied"))
            for r in report["images"] for p in r["places"]]
    dates = np.array([a for a, _, _ in data]); scores = np.array([b for _, b, _ in data])
    y = np.array([c for _, _, c in data])
    if len(set(dates)) < 2 or set(y) != {0, 1}:
        raise ValueError("Deux dates et deux classes sont nécessaires.")
    grid = np.round(np.arange(-.50, 2.001, .05), 2)

    def pick(mask):
        return float(max(grid, key=lambda t: (f1_score(y[mask], scores[mask] > t, average="macro", zero_division=0),
                                             -abs(t + .15))))

    oof = np.zeros_like(y); folds = []
    for date in sorted(set(dates)):
        mask = dates == date
        threshold = pick(~mask)
        oof[mask] = scores[mask] > threshold
        folds.append(dict(date=date, seuil=threshold, observations=int(mask.sum())))
    threshold = pick(np.ones(len(y), dtype=bool))
    return dict(seuil=threshold, seuil_v3=-.15, plis=folds, observations=len(y),
                macro_f1_v3=float(f1_score(y, scores > -.15, average="macro")),
                macro_f1_dates_exclues=float(f1_score(y, oof, average="macro")),
                matrice_dates_exclues=confusion_matrix(y, oof, labels=[0, 1]).tolist())


def main():
    directory = ROOT / "artifacts/evaluation_ufpr04"
    report = calibrate(directory / "valid_baseline.json")
    (directory / "calibration.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
