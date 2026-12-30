"""Vue fixe PKLot UFPR04 : 28 places XML, HOG/LBP/SVM V3 inchangé."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from smartparking import dataset_v3 as D
from smartparking import pipeline_v3 as P

ROOT = P.ROOT
CONFIG = ROOT / "configs" / "parking_ufpr04.json"
DIRECTORY = ROOT / "models" / "ufpr04"


def load_model() -> P.ModelV3:
    # Vérifie d'abord toutes les empreintes des fichiers du modèle V3 figé.
    base = P.load_model()
    meta = json.loads((DIRECTORY / "model_info.json").read_text(encoding="utf-8"))
    for path, key in ((CONFIG, "configuration_sha256"), (DIRECTORY / "reference.jpg", "reference_sha256"),
                      (P.MODELS_V3 / "svm_pipeline.joblib", "svm_sha256")):
        if P.sha256(path) != meta[key]:
            raise ValueError(f"Empreinte invalide pour {path.name}.")
    places = P.load_places_v3(CONFIG)
    if len(places) != 28 or any(p.fiabilite != "verifiee" for p in places):
        raise ValueError("La configuration UFPR04 doit contenir 28 régions XML vérifiées.")
    info = copy.deepcopy(base.info)
    info["incertitude"]["seuil"] = float(meta["seuil_svm"])
    # Le fond vide PUCPR n'est pas applicable à UFPR04.
    info["incertitude"]["accord_fond_pour"] = []
    reference = D.read_bgr(DIRECTORY / "reference.jpg")
    return P.ModelV3(base.pipeline, info, places, reference, reference)


def analyse(image, model, contourner_cadrage=False):
    result = P.analyse(image, model, contourner_cadrage=contourner_cadrage)
    for place in result.places:
        place.signal_fond = None
    return result
