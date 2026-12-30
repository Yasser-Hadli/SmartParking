"""Construit une configuration fixe depuis l'annotation d'une seule image Train PKLot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from smartparking.pipeline_ufpr04 import ROOT


def build(sample: dict) -> dict:
    if sample.get("source") != "ufpr04":
        raise ValueError("La référence doit provenir de la caméra UFPR04.")
    regions = []
    for spot in sample["parking_spaces"]["polylines"]:
        points = np.asarray(spot["points"][0], dtype=float)
        if points.shape != (4, 2) or not np.isfinite(points).all() or (points < 0).any() or (points > 1).any():
            raise ValueError("Polygone Train invalide.")
        regions.append(dict(id=f"P{int(spot['space_id']):03}", type="polygon",
                            points=np.rint(points * [1280, 720]).astype(int).tolist(), fiabilite="verifiee",
                            source="PKLot UFPR04 reference Train"))
    if len(regions) != 28 or len({r["id"] for r in regions}) != 28:
        raise ValueError("Il faut exactement 28 identifiants distincts.")
    return dict(reference=dict(camera_id="pklot_ufpr04_decembre", image="models/ufpr04/reference.jpg",
                               width=1280, height=720),
                description="28 places annotées UFPR04 : zone centrale seulement, géométrie fixe apprise sur une image Train.",
                regions=regions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-source", type=Path, required=True, help="samples.json du miroir PKLot")
    parser.add_argument("--sortie", type=Path, required=True, help="Nouveau fichier JSON, jamais écrasé")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "annotations/ufpr04/selection_evaluation.json").read_text(encoding="utf-8"))
    references = [x for x in manifest["images"] if x["split"] == "reference"]
    if len(references) != 1:
        raise ValueError("Une seule référence Train est attendue.")
    target = references[0]["source"]
    content = args.annotations_source.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    pos = content.index("[") + 1
    while True:
        while content[pos] in " ,\r\n\t":
            pos += 1
        if content[pos] == "]":
            raise ValueError("Image de référence absente de la source.")
        sample, pos = decoder.raw_decode(content, pos)
        if sample.get("filepath") == target and sample.get("source") == "ufpr04":
            result = build(sample)
            break
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    with args.sortie.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(args.sortie)


if __name__ == "__main__":
    main()
