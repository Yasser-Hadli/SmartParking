"""Récupère les images PKLot sélectionnées sans remplacer les fichiers existants."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from smartparking.pipeline_ufpr04 import ROOT


def main():
    manifest = ROOT / "annotations/ufpr04/selection_evaluation.json"
    entries = json.loads(manifest.read_text(encoding="utf-8"))["images"]
    roots = [(ROOT / p).resolve() for p in ("demo_images/ufpr04", "data/ufpr04/validation", "models/ufpr04")]
    for entry in entries:
        target = (ROOT / entry["image"]).resolve()
        source = entry["source"]
        if not any(root in target.parents for root in roots) or not source.startswith("data/data_"):
            raise ValueError("Chemin inattendu dans la sélection.")
        if target.exists():
            print(f"Présent : {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = "https://huggingface.co/datasets/Voxel51/PKLot/resolve/main/" + quote(source, safe="/")
        fd, tmp = tempfile.mkstemp(prefix="pklot_", dir=target.parent)
        try:
            with os.fdopen(fd, "wb") as out, urlopen(url, timeout=60) as response:
                while block := response.read(1024 * 1024):
                    out.write(block)
            os.rename(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        print(f"Téléchargé : {target}")


if __name__ == "__main__":
    main()
