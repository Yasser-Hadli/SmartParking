"""Inventaire reproductible des régions V3, sans vérité terrain ni modification du modèle."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from smartparking import pipeline_v3 as P
from smartparking.revue_geometrie import group_of


def run(images: list[Path], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    model = P.load_model()
    rows = []
    summaries = []
    for path in images:
        try:
            data = np.fromfile(str(path), dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        except OSError:
            image = None
        if image is None:
            summaries.append(dict(image=str(path), statut="illisible"))
            continue
        result = P.analyse(image, model)
        summaries.append(P.report(result, str(path)))
        if result.statut != "analysee":
            continue
        cv2.imencode(".png", P.render(result, show_ids=True, show_unanalysed_ids=True))[1].tofile(str(output / (path.stem + "_regions.png")))
        for place in result.places:
            rows.append(dict(image=path.name, groupe=group_of(place.id) if place.id >= "P101" else "XML",
                             id=place.id, fiabilite=place.fiabilite, etat=place.etat,
                             score=place.score, signal_fond=place.signal_fond, motif=place.motif,
                             priorite="1_non_analysee" if place.etat == "non_fiable" else
                                      "2_incertaine" if place.etat == "incertaine" else "3_a_verifier",
                             conclusion="à vérifier sur image : aucune vérité terrain déduite"))
    columns = ["image", "groupe", "id", "fiabilite", "etat", "score", "signal_fond", "motif", "priorite", "conclusion"]
    with (output / "regions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda x: (x["priorite"], x["groupe"], x["id"], x["image"])))
    (output / "analyses.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--sortie", required=True, type=Path)
    args = parser.parse_args()
    run(args.images, args.sortie)


if __name__ == "__main__":
    main()
