"""Évaluation hors inférence sur les labels PKLot, séparée par date."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from sklearn.metrics import confusion_matrix, classification_report

from smartparking import dataset_v3 as D, pipeline_ufpr04 as U, pipeline_v3 as P


def evaluate(split: str, output: Path, baseline_v3: bool = False) -> dict:
    if baseline_v3 and split != "valid":
        raise ValueError("La baseline de calibration est réservée à Validation.")
    entries = json.loads((U.ROOT / "annotations/ufpr04/selection_evaluation.json").read_text(encoding="utf-8"))["images"]
    entries = [e for e in entries if e["split"] == split]
    model = U.load_model()
    if baseline_v3:
        model.info["incertitude"]["seuil"] = json.loads(
            (P.MODELS_V3 / "model_info.json").read_text(encoding="utf-8"))["incertitude"]["seuil"]
    output.mkdir(parents=True, exist_ok=True)
    truth, predictions, rows = [], [], []
    for entry in entries:
        # L'inférence ne reçoit que l'image et le modèle ; les labels sont comparés après.
        result = U.analyse(D.read_bgr(U.ROOT / entry["image"]), model)
        row = dict(image=entry["image"], date=entry["date"], statut=result.statut,
                   raison=result.message, temps_ms=result.temps_ms, comparables=0, erreurs=0, abstentions=0,
                   places=[])
        if result.statut == "analysee":
            for p in result.places:
                label = entry["labels"].get(str(int(p.id[1:])))
                if label not in ("occupied", "not occupied"):
                    continue
                row["places"].append(dict(id=p.id, label=label, prediction=p.etat, score=p.score))
                row["comparables"] += 1
                if p.etat not in ("libre", "occupee"):
                    row["abstentions"] += 1
                    continue
                y, pred = int(label == "occupied"), int(p.etat == "occupee")
                truth.append(y); predictions.append(pred)
                row["erreurs"] += int(y != pred)
            row["bilan"] = result.bilan()
            if split == "demo":
                png = output / (Path(entry["image"]).stem + "_resultat.png")
                ok, buf = cv2.imencode(".png", P.render(result, show_ids=True))
                if not ok:
                    raise ValueError(f"Encodage impossible : {png}")
                buf.tofile(str(png))
        rows.append(row)
        print(entry["image"], result.statut, row["erreurs"], row["comparables"], flush=True)
    report = dict(split=split, images=rows, images_acceptees=sum(r["statut"] == "analysee" for r in rows),
                  images_refusees=sum(r["statut"] != "analysee" for r in rows),
                  matrice=confusion_matrix(truth, predictions, labels=[0, 1]).tolist(),
                  classification=classification_report(truth, predictions, labels=[0, 1], output_dict=True,
                                                       zero_division=0),
                  abstentions=sum(r["abstentions"] for r in rows),
                  avertissement="Métriques sur les places étiquetées des images acceptées ; refus séparés.")
    name = "valid_baseline.json" if baseline_v3 else split + ".json"
    (output / name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("valid", "demo"), required=True)
    parser.add_argument("--sortie", type=Path, default=U.ROOT / "artifacts/evaluation_ufpr04")
    parser.add_argument("--baseline-v3", action="store_true", help="Seuil V3 initial ; uniquement sur Validation")
    args = parser.parse_args()
    evaluate(args.split, args.sortie, args.baseline_v3)


if __name__ == "__main__":
    main()
