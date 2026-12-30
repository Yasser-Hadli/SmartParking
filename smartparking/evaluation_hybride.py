"""Comparaison descriptive V3/hybride ; aucune annotation utilisée à l'inférence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from smartparking import hybride_v3 as H, pipeline_v3 as P
from smartparking.app_smartparking import side_by_side


def run(paths: list[Path], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    original, experimental, detector = P.load_model(), H.load_model(), H.Detector()
    records = []
    for path in paths:
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Image illisible : {path}")
        before = P.analyse(img, original)
        after = H.analyse(img, experimental, detector)
        changes = []
        if before.statut == after.statut == "analysee":
            changes = [dict(id=a.id, avant=a.etat, apres=b.etat, motif=b.motif)
                       for a, b in zip(before.places, after.places) if a.etat != b.etat]
            pic = side_by_side(P.render(before), H.render(after), ("V3 originale", "V3 hybride - experimental"))
            ok, buf = cv2.imencode(".png", pic)
            if not ok:
                raise ValueError("Encodage PNG impossible")
            buf.tofile(str(output / (path.stem + "_comparaison.png")))
        vehicles = getattr(after, "vehicles", [])
        records.append(dict(image=path.name, original=P.report(before), hybride=P.report(after), changements=changes,
                            vehicules=[dict(boite=v.box, score=v.score, classe=v.classe,
                                           place=v.place, statut=v.statut) for v in vehicles]))
        print(path.name, before.statut, after.statut, len(vehicles), len(changes), flush=True)
    (output / "comparaison.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--sortie", required=True, type=Path)
    args = parser.parse_args()
    run(args.images, args.sortie)


if __name__ == "__main__":
    main()
