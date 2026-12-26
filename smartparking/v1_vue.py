"""Vue V1 dans l'application SmartParking : adaptateur d'affichage, sans aucune modification de V1.

V1 est exécutée avec son VÉRITABLE pipeline : smartparking.demo_predict.classify_frame (contrôle de cadrage
check_view de demo_fixed.py, régions de configs/parking_auto.json, descripteurs features.extract_features,
SVM gelé models/svm_pipeline.joblib). Ce module ne fait que :
  1. charger ces fichiers en vérifiant l'empreinte SHA-256 du pipeline (aucune écriture) ;
  2. réduire l'image 1280×720 en 640×640 (cv2.INTER_AREA), format des données V1 — exactement comme
     l'évaluation finale Test (smartparking/evaluation_test.py) ;
  3. remettre les rectangles V1 à l'échelle de l'image affichée, POUR L'AFFICHAGE SEULEMENT ;
  4. comparer les décisions V1 et V3 sur P001–P100 (désaccords, jamais présentés comme des erreurs :
     aucune annotation n'est lue ici).

Limites de V1 rappelées à l'utilisateur : 100 places seulement, pas de classe « incertaine », boîtes
rectangulaires, modèle appris sur des exports Roboflow 640×640.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from smartparking.classifier import load_pipeline
from smartparking.demo_predict import classify_frame
from smartparking.localization import load_config

ROOT = Path(__file__).resolve().parents[1]
V1_SIZE = (640, 640)                       # (largeur, hauteur) des images V1
COLORS_V1 = {"libre": (149, 201, 54), "occupee": (112, 107, 240)}   # BGR, mêmes teintes que V3
PRETRAITEMENT = {
    "V1": "image réduite en 640×640 (étirée), contrôle de cadrage ORB 640×640 strict (dérive ≤ 4 px), "
          "rectangle de chaque place redimensionné en 96×96, HOG + LBP, SVM linéaire C = 1e-5, seuil 0 ; "
          "deux états seulement (libre / occupée).",
    "V3": "image d'origine 1280×720, contrôle de qualité puis cadrage ORB 1280×720 avec recalage (dérive ≤ 24 px), "
          "rectangle englobant du polygone en 96×96 avec masque elliptique, HOG + LBP, SVM linéaire C = 1e-4, "
          "seuil −0,15 ; classe « incertaine » pour les places estimées.",
}


@dataclass
class MoteurV1:
    config: Any
    reference: np.ndarray                  # image de référence 640×640 de V1
    info: dict
    pipeline: Any

    @property
    def ids(self) -> list[str]:
        return [r.id for r in self.config.regions]


@dataclass
class PlaceV1:
    id: str
    etat: str                              # libre | occupee (V1 n'a pas d'autre état)
    bbox_640: tuple[int, int, int, int]    # (x1, y1, x2, y2) dans l'image 640×640 de V1
    polygon: np.ndarray                    # rectangle remis à l'échelle de l'image affichée (4 sommets)
    vignette: np.ndarray | None            # vignette 96×96 réellement classée par V1
    fiabilite: str = "v1"
    score: float | None = None             # V1 ne fournit que la décision 0/1
    signal_fond: float | None = None
    motif: str = ""


@dataclass
class AnalyseV1:
    statut: str                            # analysee | rejetee (même vocabulaire que pipeline_v3.Analyse)
    message: str
    cadrage: dict
    places: list[PlaceV1]
    temps_ms: dict
    image: np.ndarray                      # image affichée (celle reçue, non modifiée)
    diagnostic: bool = False               # True : cadrage refusé mais contourné à la demande
    etape_refus: str | None = None
    avertissements: list[str] = field(default_factory=list)

    def compte(self) -> dict:
        lib = sum(1 for p in self.places if p.etat == "libre")
        occ = sum(1 for p in self.places if p.etat == "occupee")
        return dict(libre=lib, occupee=occ, total=len(self.places),
                    taux_occupation=occ / (lib + occ) if lib + occ else None)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_v1(root: Path | str = ROOT) -> MoteurV1:
    """Charge les fichiers ORIGINAUX de V1 en lecture seule ; refuse un pipeline qui ne correspond pas
    à l'empreinte de models/model_info.json."""
    root = Path(root)
    config = load_config(root / "configs" / "parking_auto.json")
    ref_path = root / "demo_images" / config.reference_image
    reference = cv2.imdecode(np.frombuffer(ref_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if reference is None or reference.shape[:2] != (config.height, config.width):
        raise ValueError("Image de référence V1 illisible ou de dimensions inattendues.")
    info = json.loads((root / "models" / "model_info.json").read_text(encoding="utf-8"))
    for key in ("mode", "C", "pipeline_sha256"):
        if key not in info:
            raise ValueError(f"models/model_info.json incomplet : clé « {key} » absente.")
    pipe_path = root / "models" / "svm_pipeline.joblib"
    if sha256(pipe_path) != info["pipeline_sha256"]:
        raise ValueError("models/svm_pipeline.joblib ne correspond pas à l'empreinte de model_info.json.")
    pipeline = load_pipeline(pipe_path)
    return MoteurV1(config=config, reference=reference, info=info, pipeline=pipeline)


def charger_v1(root: Path | str = ROOT) -> tuple[MoteurV1 | None, str | None]:
    """(moteur, None) ou (None, message lisible) : un échec de V1 ne doit jamais empêcher V3 de fonctionner."""
    try:
        return load_v1(root), None
    except FileNotFoundError as exc:
        return None, f"V1 indisponible : fichier manquant ({Path(exc.filename).name if exc.filename else exc})."
    except Exception as exc:
        return None, f"V1 indisponible : {exc}"


def _rect(bbox, sx: float, sy: float) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return np.array([[x1 * sx, y1 * sy], [x2 * sx, y1 * sy], [x2 * sx, y2 * sy], [x1 * sx, y2 * sy]], float)


def analyse_v1(image: np.ndarray, moteur: MoteurV1, contourner_cadrage: bool = False) -> AnalyseV1:
    """Analyse V1 d'une image du parking (n'importe quelle taille, en pratique 1280×720).

    Cadrage refusé et non contourné -> statut « rejetee », AUCUNE place renvoyée.
    Cadrage refusé et contourné -> statut « analysee » avec diagnostic=True (résultat non opérationnel)."""
    t0 = time.perf_counter()
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Image BGR uint8 à 3 canaux attendue.")
    h, w = image.shape[:2]
    img640 = cv2.resize(image, V1_SIZE, interpolation=cv2.INTER_AREA)
    t1 = time.perf_counter()
    mode = moteur.info["mode"]
    try:
        res = classify_frame(moteur.reference, img640, moteur.config, moteur.pipeline, mode,
                             appliquer_check_view=not contourner_cadrage)
    except ValueError as exc:                                  # refus du contrôle de cadrage V1
        total = (time.perf_counter() - t0) * 1000
        return AnalyseV1("rejetee", str(exc), dict(verdict="refuse", raison=str(exc)), [],
                         dict(reduction=(t1 - t0) * 1000, total=total), image, etape_refus="cadrage")
    total = (time.perf_counter() - t0) * 1000
    check = {k: v for k, v in res["check"].items() if k != "matrix"}
    refuse = check.get("verdict_informatif") == "refuse"
    check["verdict"] = "refuse_contourne" if refuse else "accepte"
    sx, sy = w / V1_SIZE[0], h / V1_SIZE[1]
    places = [PlaceV1(s.id, "libre" if int(s.label) == 0 else "occupee", tuple(int(v) for v in s.bbox),
                      _rect(s.bbox, sx, sy), s.image) for s in res["spots"]]
    msg = (f"Cadrage V1 refusé ({check.get('raison', '')}) : contrôle contourné, résultat non opérationnel."
           if refuse else "Cadrage V1 accepté.")
    temps = dict(reduction=(t1 - t0) * 1000, descripteurs=res["extraction_s"] * 1000, svm=res["svm_s"] * 1000,
                 total=total)
    return AnalyseV1("analysee", msg, check, places, temps, image, diagnostic=refuse)


def render_v1(result: AnalyseV1, show_ids: bool = False, alpha: float = 0.28,
              highlight: str | None = None) -> np.ndarray:
    """Rectangles V1 (vert = libre, rouge = occupée) sur l'image reçue ; image seule si refusée."""
    img = result.image.copy()
    if result.statut != "analysee":
        return img
    fill = img.copy()
    for p in result.places:
        cv2.fillPoly(fill, [np.int32(np.rint(p.polygon))], COLORS_V1[p.etat])
    img = cv2.addWeighted(fill, alpha, img, 1 - alpha, 0)
    for p in result.places:
        poly = [np.int32(np.rint(p.polygon))]
        cv2.polylines(img, poly, True, COLORS_V1[p.etat], 2, cv2.LINE_AA)
        if p.id == highlight:
            cv2.polylines(img, poly, True, (255, 255, 255), 3, cv2.LINE_AA)
        if show_ids:
            c = p.polygon.mean(0)
            cv2.putText(img, p.id[1:], (int(c[0]) - 9, int(c[1]) + 4), cv2.FONT_HERSHEY_PLAIN, 0.8,
                        (255, 255, 255), 1, cv2.LINE_AA)
    if result.diagnostic:
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (60, 60, 230), 6)
    return img


def comparer(r1: AnalyseV1 | None, r3) -> dict:
    """Accords et désaccords V1/V3 sur les places communes P001–P100.

    Un désaccord n'est PAS une erreur : sans vérité terrain, on ne sait pas laquelle des deux a raison.
    Les places incertaines en V3 ne sont pas comparables (V1 n'a pas cette classe) et sont listées à part."""
    if r1 is None or r3 is None or r1.statut != "analysee" or r3.statut != "analysee":
        return dict(comparable=False, raison="les deux versions doivent avoir analysé l'image")
    v1 = {p.id: p.etat for p in r1.places}
    v3 = {p.id: p.etat for p in r3.places if p.id in v1}
    communes = sorted(set(v1) & set(v3))
    decidees = [i for i in communes if v3[i] in ("libre", "occupee")]
    desaccords = [(i, v1[i], v3[i]) for i in decidees if v1[i] != v3[i]]
    return dict(comparable=True, communes=len(communes), comparees=len(decidees),
                accords=len(decidees) - len(desaccords), desaccords=desaccords,
                v3_incertaines=[i for i in communes if v3[i] == "incertaine"],
                v3_non_analysees=[i for i in communes if v3[i] == "non_fiable"],
                diagnostic=bool(r1.diagnostic or r3.diagnostic))


def report_v1(result: AnalyseV1, source: str | None = None) -> dict:
    return dict(version="V1", source=source, statut=result.statut, message=result.message,
                cadrage=result.cadrage, diagnostic=result.diagnostic,
                bilan=result.compte() if result.statut == "analysee" else None,
                temps_ms={k: round(v, 1) for k, v in result.temps_ms.items()},
                pretraitement=PRETRAITEMENT["V1"],
                places=[dict(id=p.id, etat=p.etat, bbox_640=list(p.bbox_640)) for p in result.places])


def performance_test(path: Path, info_v1: dict | None, info_v3: dict | None) -> str:
    """Rappel de la SEULE comparaison de performance valable (évaluation finale unique, mêmes images et mêmes
    étiquettes). Affiché seulement si l'évaluation porte sur ces modèles exacts (mêmes empreintes)."""
    try:
        r = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "Évaluation Test commune indisponible."
    emp = r.get("empreintes_avant", {})
    if (info_v1 is None or info_v3 is None
            or emp.get("models/svm_pipeline.joblib") != info_v1.get("pipeline_sha256")
            or emp.get("models/v3/svm_pipeline.joblib") != info_v3.get("pipeline_sha256")):
        return "Évaluation Test commune non applicable à ces modèles (empreintes différentes)."
    a1, a3 = r["principal"]["V1"]["accuracy"], r["principal"]["V3"]["accuracy"]
    f = lambda v: f"{100 * v:.2f}".replace(".", ",")
    return (f"Performance mesurée (Test, mêmes {r['donnees']['images_test']} images et mêmes étiquettes XML, "
            f"P001–P100) : V1 {f(a1)} %, V3 {f(a3)} %.")
