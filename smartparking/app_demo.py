"""SmartParking : tableau de bord de démonstration (Tkinter, sans dépendance supplémentaire).

L'interface réutilise directement le pipeline existant :
``classify_frame`` (check_view -> extract_spots -> extract_features -> predict ->
attach_predictions) et ``render`` de ``smartparking.demo_predict``. Aucune annotation
COCO n'est lue, aucune prédiction, aucun seuil ni aucune décision du modèle n'est modifié.
``check_view`` est appliqué par défaut ; le mode diagnostic doit être coché explicitement.

Deux pipelines sont proposés : v1 (référence du polycope, demo_predict.py, inchangé) et v2
(smartparking.pipeline_v2 : masque statique + recalage affine, masque elliptique, seuil
choisi sur Validation). La v2 n'est proposée que si models/v2/ est présent et intègre.

Lancement depuis la racine du dépôt :
    python -m smartparking.app_demo
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from smartparking.classifier import load_pipeline
from smartparking.demo_predict import classify_frame, render
from smartparking.features import extract_features
from smartparking.localization import load_config
from smartparking.pipeline_v2 import classify_frame_v2, load_v2

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "demo_images" / "train"
DATASET_DIR = ROOT / "demo_images"
CONFIG_PATH = ROOT / "configs" / "parking_auto.json"            # configuration v1 (boîtes COCO), inchangée
CONFIG_V2_PATH = ROOT / "configs" / "parking_v2_ajuste.json"    # configuration v2 (polygones recalés au sol)
CONFIG_COMPLET_PATH = ROOT / "configs" / "parking_complet.json"  # 100 places v2 + places hors protocole (P101…)
CONFIG_FILES = {"v1": "parking_auto.json", "v2": "parking_v2_ajuste.json", "complet": "parking_complet.json"}
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")

log = logging.getLogger("smartparking.app_demo")

COL = {
    "bg": "#101B2A",        # bleu nuit : arrière-plan
    "card": "#202D3C",      # anthracite : panneaux
    "border": "#344457",    # gris ardoise : bordures
    "text": "#F5F2EA",      # blanc cassé : texte principal
    "muted": "#A9B6C6",     # gris clair : texte secondaire
    "free": "#36C995",      # vert émeraude : libre / positif
    "occupied": "#F06B70",  # rouge corail : occupé / alerte
    "info": "#70B7E8",      # bleu clair : technique / actions secondaires
}


def _bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def _mix(hex_a: str, hex_b: str, t: float) -> str:
    """Couleur hex : t * a + (1 - t) * b (pastilles de légende)."""
    a = [int(hex_a.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    b = [int(hex_b.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{round(t * x + (1 - t) * y):02X}" for x, y in zip(a, b))


PREVIEW_ALPHA = 0.18  # remplissage semi-transparent des places dans l'aperçu


# ============================================================== fonctions sans interface
def bgr_to_png_b64(image_bgr: np.ndarray) -> str:
    """Encode une image OpenCV BGR uint8 (H, W, 3) en PNG Base64 pour ``tk.PhotoImage(data=...)``."""
    if (not isinstance(image_bgr, np.ndarray) or image_bgr.dtype != np.uint8 or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3 or image_bgr.shape[0] == 0 or image_bgr.shape[1] == 0):
        raise ValueError("Image invalide : un tableau BGR uint8 de forme (H, W, 3) non vide est attendu.")
    ok, buffer = cv2.imencode(".png", image_bgr)
    if not ok:
        raise ValueError("Échec de l'encodage PNG de l'image.")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def read_image(path: Path | str) -> np.ndarray:
    """Lecture portable (chemins accentués compris) d'une image couleur BGR uint8."""
    path = Path(path)
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Image illisible ou format non pris en charge : {path.name}")
    return image


def list_demo_images(directory: Path | str = DEMO_DIR) -> list[Path]:
    """Images JPG/PNG du dossier de démonstration, triées par nom (donc par date)."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def display_name(path: Path | str) -> str:
    """'2012-10-31_06_22_58_jpg.rf.xxx.jpg' -> '31/10/2012  06:22:58' ; sinon le nom du fichier."""
    path = Path(path)
    stem = path.stem.split("_jpg.rf.")[0]
    try:
        date, hh, mm, ss = stem.split("_")
        year, month, day = date.split("-")
        if not all(x.isdigit() for x in (year, month, day, hh, mm, ss)):
            raise ValueError
        return f"{day}/{month}/{year}  {hh}:{mm}:{ss}"
    except ValueError:
        return path.name


def fit_size(width: int, height: int, max_width: int, max_height: int) -> tuple[int, int]:
    """Plus grande taille qui tient dans (max_width, max_height) en conservant le ratio."""
    if min(width, height, max_width, max_height) <= 0:
        return 0, 0
    scale = min(max_width / width, max_height / height)
    return max(1, int(width * scale)), max(1, int(height * scale))


def fr_number(value: float, decimals: int = 1) -> str:
    return f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",")


@dataclass(frozen=True)
class Resources:
    """Ressources chargées une seule fois au démarrage."""
    config: Any
    reference: np.ndarray
    info: dict
    pipeline: Any
    pipeline_v2: Any = None           # None si models/v2/ est absent ou invalide
    info_v2: dict | None = None
    v2_error: str = ""
    config_v2: Any = None             # configs/parking_v2_ajuste.json ; None si absent ou invalide
    config_v2_error: str = ""
    config_complet: Any = None        # configs/parking_complet.json ; None si absent ou invalide
    config_complet_error: str = ""

    def config_for(self, name: str):
        """Configuration de places : "v1" (parking_auto.json), "v2" (parking_v2_ajuste.json) ou "complet"."""
        return {"v1": self.config, "v2": self.config_v2, "complet": self.config_complet}[name]

    @property
    def has_v2(self) -> bool:
        return self.pipeline_v2 is not None and self.info_v2 is not None

    @property
    def threshold_v2(self) -> float:
        return float(self.info_v2["threshold"])

    @property
    def modele_v2(self) -> str:
        return (f"SVM lineaire v2 (masque ellipse, recalage), C={float(self.info_v2['C']):g}, "
                f"seuil={self.threshold_v2:+.2f}")

    @property
    def mode(self) -> str:
        return str(self.info["mode"])

    @property
    def C(self) -> float:
        return float(self.info["C"])

    @property
    def modele(self) -> str:  # même libellé que smartparking.demo_predict
        return f"SVM lineaire, mode {self.mode}, C={self.C:g}"


def load_resources(root: Path | str = ROOT) -> Resources:
    """Charge configuration, image de référence, métadonnées et pipeline ; vérifie leur cohérence."""
    root = Path(root)
    config = load_config(root / "configs" / "parking_auto.json")
    reference = read_image(root / "demo_images" / config.reference_image)
    if reference.shape[:2] != (config.height, config.width):
        raise ValueError("L'image de référence ne correspond pas aux dimensions de la configuration.")
    info = json.loads((root / "models" / "model_info.json").read_text(encoding="utf-8"))
    for key in ("mode", "C"):
        if key not in info:
            raise ValueError(f"model_info.json incomplet : clé '{key}' absente.")
    pipe_path = root / "models" / "svm_pipeline.joblib"
    expected = info.get("pipeline_sha256")
    if expected and hashlib.sha256(pipe_path.read_bytes()).hexdigest() != expected:
        raise ValueError("Le pipeline sur disque ne correspond pas à l'empreinte de model_info.json.")
    pipeline = load_pipeline(pipe_path)
    if "feature_dim" in info and int(pipeline.n_features_in_) != int(info["feature_dim"]):
        raise ValueError("Dimension du pipeline incohérente avec model_info.json.")
    pipeline_v2, info_v2, v2_error = None, None, ""
    if (root / "models" / "v2" / "model_info.json").is_file():
        try:  # la v2 est facultative : son absence ou son invalidité ne bloque pas la v1
            pipeline_v2, info_v2 = load_v2(root / "models" / "v2")
        except Exception as exc:
            log.exception("Pipeline v2 indisponible")
            v2_error = f"Pipeline v2 invalide ({type(exc).__name__})."
    else:
        v2_error = "Pipeline v2 absent : lancez python -m smartparking.pipeline_v2 --train-v2."
    config_v2, config_v2_error = _load_extra_config(root / "configs" / CONFIG_FILES["v2"], config, "v2",
                                                    "python -m smartparking.config_v2")
    complet, complet_error = _load_extra_config(root / "configs" / CONFIG_FILES["complet"], config, "complète",
                                                "python -m smartparking.config_complet")
    return Resources(config=config, reference=reference, info=info, pipeline=pipeline,
                     pipeline_v2=pipeline_v2, info_v2=info_v2, v2_error=v2_error,
                     config_v2=config_v2, config_v2_error=config_v2_error,
                     config_complet=complet, config_complet_error=complet_error)


def effective_config(resources: Resources | None, version: str) -> str:
    """Configuration de places associée à la version choisie dans l'interface.

    Version 1 : toujours parking_auto.json ("v1", 100 places du polycope).
    Version 2 : parking_complet.json ("complet", toutes les places visibles) ; à défaut parking_v2_ajuste.json.
    Sans pipeline v2 utilisable, l'interface repasse en Version 1.
    """
    if resources is None or version != "v2" or not resources.has_v2:
        return "v1"
    if resources.config_complet is not None:
        return "complet"
    return "v2" if resources.config_v2 is not None else "v1"


def _load_extra_config(path: Path, base, label: str, command: str):
    """(configuration, message d'erreur) ; facultative : son absence ne bloque pas la v1."""
    if not path.is_file():
        return None, f"Configuration {label} absente : {command}."
    try:
        cfg = load_config(path)
        if (cfg.width, cfg.height, cfg.reference_image) != (base.width, base.height, base.reference_image):
            raise ValueError("référence caméra différente de la v1")
        return cfg, ""
    except Exception as exc:
        log.exception("Configuration %s indisponible", label)
        return None, f"Configuration {label} invalide ({exc})."


@dataclass
class Outcome:
    """Résultat d'une analyse. ``rendered`` n'existe que si des prédictions ont été produites."""
    statut: str                       # "acceptee" | "diagnostic" | "refusee" | "erreur"
    message: str = ""
    check: dict | None = None
    libres: int | None = None
    occupees: int | None = None
    total: int | None = None
    extraction_ms: float | None = None
    svm_ms: float | None = None
    rendered: np.ndarray | None = None   # sortie complète de render() (avec bandeau) : utilisée à l'enregistrement
    preview: np.ndarray | None = None    # aperçu GUI : même taille que l'image d'origine, sans bandeau
    spots: list = field(default_factory=list)
    predictions: dict[str, int] = field(default_factory=dict)
    version: str = "v1"
    scores: dict[str, float] | None = None  # v2 : decision_function de chaque place
    threshold: float | None = None          # v2 : seuil gelé dans models/v2/model_info.json
    config: str = "v1"                      # "v1" | "v2" | "complet" : voir CONFIG_FILES
    polygons: dict[str, tuple] | None = None  # contours des places quand la configuration a des polygones

    @property
    def has_predictions(self) -> bool:
        return self.statut in ("acceptee", "diagnostic") and self.rendered is not None


def analyse(resources: Resources, image: np.ndarray, diagnostic: bool = False, version: str = "v1",
            config: str = "v1") -> Outcome:
    """Applique le pipeline choisi sans rien en modifier (v1 par défaut : demo_predict.classify_frame).

    Mode normal : un refus de check_view (ValueError) donne ``statut='refusee'`` et AUCUNE prédiction.
    Mode diagnostic : check_view est exécuté pour information seulement (comportement de
    classify_frame avec appliquer_check_view=False) et le résultat est marqué ``diagnostic``.
    """
    if version == "v2":
        return _analyse_v2(resources, image, diagnostic, config)
    if version != "v1":
        raise ValueError(f"Pipeline inconnu : {version}")
    try:
        res = classify_frame(resources.reference, image, resources.config, resources.pipeline,
                             resources.mode, appliquer_check_view=not diagnostic)
    except ValueError as exc:
        if diagnostic:
            return Outcome("erreur", f"Image incompatible avec la configuration de la caméra : {exc}")
        return Outcome("refusee", str(exc))
    rendered = render(image, res["spots"], res, resources.modele, diagnostic=diagnostic)
    preview = overlay_preview(image, res["spots"], diagnostic=diagnostic)
    return Outcome(
        statut="diagnostic" if diagnostic else "acceptee",
        check={k: v for k, v in res["check"].items() if k != "matrix"},
        libres=res["libres"], occupees=res["occupees"], total=res["total"],
        extraction_ms=res["extraction_s"] * 1000, svm_ms=res["svm_s"] * 1000,
        rendered=rendered, preview=preview, spots=list(res["spots"]),
        predictions={s.id: int(s.label) for s in res["spots"]},
    )


def _analyse_v2(resources: Resources, image: np.ndarray, diagnostic: bool, config: str = "v1") -> Outcome:
    """v2 : cadrage sur zones statiques + recalage, masque elliptique, seuil gelé (pipeline_v2).

    config="v2" : places de configs/parking_v2_ajuste.json, redressées par perspective (extract_spots_v2).
    config="complet" : configs/parking_complet.json (les mêmes 100 places + places hors protocole P101…).
    """
    if config not in CONFIG_FILES:
        raise ValueError(f"Configuration inconnue : {config}")
    if not resources.has_v2:
        return Outcome("erreur", resources.v2_error or "Pipeline v2 indisponible.", version="v2", config=config)
    cfg = resources.config_for(config)
    if cfg is None:
        error = resources.config_v2_error if config == "v2" else resources.config_complet_error
        return Outcome("erreur", error or f"Configuration {config} indisponible.", version="v2", config=config)
    try:
        res = classify_frame_v2(resources.reference, image, cfg, resources.pipeline_v2,
                                resources.threshold_v2, appliquer_check_view=not diagnostic)
    except ValueError as exc:
        if diagnostic:
            return Outcome("erreur", f"Image incompatible avec la configuration de la caméra : {exc}", version="v2",
                           config=config)
        return Outcome("refusee", str(exc), version="v2", config=config)
    shown = res["aligned"]  # les places sont définies dans le repère de la référence
    polygons = {r.id: r.polygon for r in cfg.regions} if config != "v1" else None
    if polygons is None:
        rendered = render(shown, res["spots"], res, resources.modele_v2, diagnostic=diagnostic)
    else:  # même bandeau que render(), contours polygonaux à la place des rectangles
        places = "parking complet (polygones)" if config == "complet" else "places v2 (polygones)"
        rendered = render(shown, [], res, f"{resources.modele_v2}, {places}", diagnostic=diagnostic)
        rendered[rendered.shape[0] - shown.shape[0]:] = draw_polygons(shown, res["spots"], polygons)
    return Outcome(
        statut="diagnostic" if diagnostic else "acceptee",
        check={k: v for k, v in res["check"].items() if k != "matrix"},
        libres=res["libres"], occupees=res["occupees"], total=res["total"],
        extraction_ms=res["extraction_s"] * 1000, svm_ms=res["svm_s"] * 1000,
        rendered=rendered, preview=overlay_preview(shown, res["spots"], diagnostic=diagnostic, polygons=polygons),
        spots=list(res["spots"]), predictions={s.id: int(s.label) for s in res["spots"]}, version="v2",
        scores=res["scores"], threshold=res["threshold"], config=config, polygons=polygons,
    )


def draw_polygons(image: np.ndarray, spots, polygons: dict) -> np.ndarray:
    """Image enregistrée (config v2) : contours polygonaux vert/rouge et identifiants, comme render() en v1."""
    out = image.copy()
    for s in spots:
        pts = np.array(polygons[s.id], np.int32)
        cv2.polylines(out, [pts], True, (0, 200, 0) if s.label == 0 else (0, 0, 255), 2, cv2.LINE_AA)
        x, y = int(pts[:, 0].min()), int(max(10, pts[:, 1].min() - 3))
        cv2.putText(out, s.id, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .33, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(out, s.id, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .33, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def overlay_preview(image: np.ndarray, spots, diagnostic: bool = False, polygons: dict | None = None) -> np.ndarray:
    """Aperçu de même taille que ``image`` : places colorées selon les prédictions déjà calculées.

    Remplissage semi-transparent (PREVIEW_ALPHA) + bordure nette ; un badge rouge en coin
    signale le mode diagnostic. Aucune prédiction n'est calculée ni modifiée ici.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Image BGR uint8 (H, W, 3) attendue.")
    fill = image.copy()
    color = lambda s: _bgr(COL["free"] if s.label == 0 else COL["occupied"])
    for s in spots:
        if polygons is not None:
            cv2.fillPoly(fill, [np.array(polygons[s.id], np.int32)], color(s))
        else:
            x1, y1, x2, y2 = s.bbox
            cv2.rectangle(fill, (x1, y1), (x2 - 1, y2 - 1), color(s), -1)
    out = cv2.addWeighted(fill, PREVIEW_ALPHA, image, 1.0 - PREVIEW_ALPHA, 0)
    for s in spots:
        if polygons is not None:
            cv2.polylines(out, [np.array(polygons[s.id], np.int32)], True, color(s), 2, cv2.LINE_AA)
        else:
            x1, y1, x2, y2 = s.bbox
            cv2.rectangle(out, (x1, y1), (x2 - 1, y2 - 1), color(s), 2, cv2.LINE_AA)
    if diagnostic:
        text, font, scale = "DIAGNOSTIC", cv2.FONT_HERSHEY_SIMPLEX, 0.5
        (tw, th), base = cv2.getTextSize(text, font, scale, 1)
        cv2.rectangle(out, (8, 8), (8 + tw + 16, 8 + th + base + 10), _bgr(COL["occupied"]), -1)
        cv2.putText(out, text, (16, 8 + th + 5), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def decision_scores(resources: Resources, spots) -> dict[str, float] | None:
    """Score ``decision_function`` du pipeline gelé pour chaque place, à titre informatif.

    Les descripteurs sont recalculés sur les mêmes vignettes 96x96 que classify_frame. Les
    scores ne sont renvoyés que si leur signe redonne EXACTEMENT les classes prédites
    (score > 0 <=> occupée) ; sinon ``None`` et rien n'est affiché.
    """
    if not spots or not hasattr(resources.pipeline, "decision_function"):
        return None
    X = extract_features([s.image for s in spots], mode=resources.mode)
    scores = np.asarray(resources.pipeline.decision_function(X.astype(np.float32, copy=False)), dtype=float).ravel()
    labels = np.array([int(s.label) for s in spots])
    if scores.shape != labels.shape or not np.array_equal((scores > 0).astype(int), labels):
        log.warning("Scores SVM incohérents avec les prédictions : non affichés.")
        return None
    return {s.id: float(v) for s, v in zip(spots, scores)}


def spot_at(spots, x: float, y: float, polygons: dict | None = None):
    """Place contenant le point (x, y) en coordonnées image ; la plus centrée si plusieurs se chevauchent.
    Avec ``polygons`` (config v2), le test se fait sur le contour polygonal."""
    best, best_d = None, None
    for s in spots:
        x1, y1, x2, y2 = s.bbox
        inside = (x1 <= x < x2 and y1 <= y < y2) if polygons is None else \
            cv2.pointPolygonTest(np.array(polygons[s.id], np.float32), (float(x), float(y)), False) >= 0
        if inside:
            d = ((x - (x1 + x2) / 2) / max(1, x2 - x1)) ** 2 + ((y - (y1 + y2) / 2) / max(1, y2 - y1)) ** 2
            if best_d is None or d < best_d:
                best, best_d = s, d
    return best


def _signed(value: float) -> str:
    return f"{'+' if value >= 0 else '−'}{fr_number(abs(value), 2)}"


def hover_text(spot, score: float | None = None, threshold: float | None = None) -> str:
    """v1 : 'Place P081  •  Prédite : OCCUPÉE (1)  •  score SVM +0,41'.
    v2 (seuil connu) : '...  •  Score SVM : +0,41 (seuil +0,10)'."""
    etat = "OCCUPÉE (1)" if int(spot.label) == 1 else "LIBRE (0)"
    text = f"Place {spot.id}  •  Prédite : {etat}"
    if score is not None and threshold is not None:
        text += f"  •  Score SVM : {_signed(score)} (seuil {_signed(threshold)})"
    elif score is not None:
        text += f"  •  score SVM {_signed(score)}"
    return text


def outcome_report(outcome: Outcome, image_path: Path | None, resources: Resources) -> dict[str, Any]:
    """Rapport JSON enregistré à côté de l'image de résultat."""
    return dict(
        image=str(image_path) if image_path else None,
        statut=outcome.statut,
        check_view_applique=outcome.statut != "diagnostic",
        cadrage=outcome.check,
        configuration=f"configs/{CONFIG_FILES[outcome.config]}",
        places_hors_protocole=(outcome.total - 100) if outcome.config == "complet" and outcome.total else 0,
        libres=outcome.libres, occupees=outcome.occupees, total=outcome.total,
        extraction_ms=outcome.extraction_ms, svm_ms=outcome.svm_ms,
        pipeline=outcome.version,
        mode=resources.mode, C=resources.C if outcome.version == "v1" else float(resources.info_v2["C"]),
        seuil=outcome.threshold, scores=outcome.scores, predictions=outcome.predictions,
        note="Predictions du modele, pas une verite terrain. Aucune annotation COCO lue.",
    )


# ============================================================== interface graphique
def _rounded_rect(canvas, x1, y1, x2, y2, r, **kw):
    r = max(0.0, min(r, (x2 - x1) / 2, (y2 - y1) / 2))
    pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
           x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return canvas.create_polygon(pts, smooth=True, splinesteps=24, **kw)


def run_app() -> None:  # pragma: no cover - boucle graphique
    import tkinter as tk
    import tkinter.font as tkfont
    from tkinter import filedialog, messagebox, ttk

    class RoundedCard(tk.Canvas):
        """Carte à coins arrondis ; le contenu se place dans ``self.inner``."""

        def __init__(self, parent, app, fill=COL["card"], outline=COL["border"], radius=12, pad=14, **kw):
            # Taille demandée minimale : c'est la grille (sticky / weight) qui dimensionne la carte.
            # Sans cela, un Canvas réclame ~10 cm de large et écrase les panneaux d'image.
            kw.setdefault("width", 1)
            kw.setdefault("height", 1)
            super().__init__(parent, bg=parent["bg"], highlightthickness=0, bd=0, **kw)
            self.fill, self.outline, self.radius, self.pad = fill, outline, app.S(radius), app.S(pad)
            self.inner = tk.Frame(self, bg=fill)
            self._win = self.create_window(self.pad, self.pad, window=self.inner, anchor="nw")
            self.bind("<Configure>", self._redraw)

        def set_outline(self, color):
            self.outline = color
            self._redraw()

        def fit_content(self):
            """Ajuste la hauteur de la carte à son contenu (textes de longueur variable)."""
            self.inner.update_idletasks()
            self.configure(height=self.inner.winfo_reqheight() + 2 * self.pad)

        def _redraw(self, _event=None):
            w, h = self.winfo_width(), self.winfo_height()
            if w < 4 or h < 4:
                return
            self.delete("bg")
            _rounded_rect(self, 1, 1, w - 2, h - 2, self.radius, fill=self.fill, outline=self.outline,
                          width=1, tags="bg")
            self.tag_lower("bg")
            self.coords(self._win, self.pad, self.pad)
            self.itemconfigure(self._win, width=max(1, w - 2 * self.pad), height=max(1, h - 2 * self.pad))

    class PillButton(tk.Canvas):
        """Bouton arrondi avec états normal, survol, pression et désactivé."""

        def __init__(self, parent, app, text, command, variant="primary", width=150, height=38):
            super().__init__(parent, width=app.S(width), height=app.S(height), bg=parent["bg"],
                             highlightthickness=0, bd=0)
            self.app, self.text, self.command, self.variant = app, text, command, variant
            self.enabled, self.hover, self.pressed = True, False, False
            for seq, fn in (("<Enter>", self._enter), ("<Leave>", self._leave),
                            ("<ButtonPress-1>", self._press), ("<ButtonRelease-1>", self._release),
                            ("<Configure>", lambda e: self._draw())):
                self.bind(seq, fn)
            self._draw()

        def set_enabled(self, enabled: bool):
            self.enabled = enabled
            self.hover = self.pressed = False
            self.configure(cursor="hand2" if enabled else "arrow")
            self._draw()

        def _colors(self):
            if self.variant == "primary":
                if not self.enabled:
                    return COL["border"], COL["border"], COL["muted"]
                fill = COL["muted"] if self.pressed else ("#FFFFFF" if self.hover else COL["text"])
                return fill, fill, COL["bg"]
            if not self.enabled:
                return COL["card"], COL["border"], "#66778A"
            if self.pressed:
                return COL["bg"], COL["info"], COL["info"]
            if self.hover:
                return COL["border"], COL["info"], COL["text"]
            return COL["card"], COL["info"], COL["info"]

        def _draw(self):
            self.delete("all")
            w, h = self.winfo_width(), self.winfo_height()
            if w < 4:
                w, h = int(self["width"]), int(self["height"])
            fill, outline, fg = self._colors()
            _rounded_rect(self, 1, 1, w - 2, h - 2, h / 2 - 1, fill=fill, outline=outline, width=1)
            self.create_text(w / 2, h / 2, text=self.text, fill=fg, font=self.app.f_button)

        def _enter(self, _e):
            if self.enabled:
                self.hover = True
                self._draw()

        def _leave(self, _e):
            self.hover = self.pressed = False
            self._draw()

        def _press(self, _e):
            if self.enabled:
                self.pressed = True
                self._draw()

        def _release(self, e):
            inside = 0 <= e.x <= self.winfo_width() and 0 <= e.y <= self.winfo_height()
            was_pressed = self.pressed
            self.pressed = False
            self._draw()
            if self.enabled and was_pressed and inside:
                self.command()

    class Segmented(tk.Canvas):
        """Sélecteur à segments (un seul choix), avec segments désactivables."""

        def __init__(self, parent, app, options, variable, command, width=250, height=34):
            super().__init__(parent, width=app.S(width), height=app.S(height), bg=parent["bg"],
                             highlightthickness=0, bd=0, cursor="hand2")
            self.app, self.options, self.var, self.command = app, options, variable, command
            self.disabled: set[str] = set()
            self.locked = False
            self.bind("<ButtonRelease-1>", self._click)
            self.bind("<Configure>", lambda e: self.draw())

        def set_disabled(self, values, locked=False):
            self.disabled, self.locked = set(values), locked
            self.draw()

        def _geom(self):
            w, h = int(self["width"]), int(self["height"])
            return w, h, (w - 2) / len(self.options)

        def draw(self):
            self.delete("all")
            w, h, seg = self._geom()
            _rounded_rect(self, 1, 1, w - 2, h - 2, h / 2 - 1, fill=COL["bg"], outline=COL["border"], width=1)
            for i, (value, label) in enumerate(self.options):
                x1, x2 = 1 + i * seg, 1 + (i + 1) * seg
                selected = self.var.get() == value
                if selected:
                    _rounded_rect(self, x1 + 3, 4, x2 - 3, h - 5, (h - 9) / 2, fill=COL["info"], outline=COL["info"])
                off = value in self.disabled or self.locked
                fg = COL["bg"] if selected else ("#66778A" if off else COL["muted"])
                self.create_text((x1 + x2) / 2, h / 2, text=label, fill=fg, font=self.app.f_button)

        def _click(self, e):
            if self.locked:
                return
            w, h, seg = self._geom()
            i = int(min(len(self.options) - 1, max(0, (e.x - 1) // seg)))
            value = self.options[i][0]
            if value in self.disabled or value == self.var.get():
                return
            self.var.set(value)
            self.draw()
            self.command()

    class ImagePanel:
        """Carte avec titre et image redimensionnée sans déformation (ou message de remplacement)."""

        def __init__(self, parent, app, title):
            self.app = app
            self.card = RoundedCard(parent, app, pad=12)
            head = tk.Frame(self.card.inner, bg=COL["card"])
            head.pack(fill="x")
            tk.Label(head, text=title, bg=COL["card"], fg=COL["muted"], font=app.f_caption).pack(side="left")
            self.meta = tk.Label(head, text="", bg=COL["card"], fg=COL["info"], font=app.f_caption)
            self.meta.pack(side="right")
            # Sous-en-tête de deux lignes sur les DEUX panneaux : les zones d'image gardent la même taille.
            sub = tk.Frame(self.card.inner, bg=COL["card"])
            sub.pack(fill="x", pady=(app.S(6), 0))
            self.build_sub(sub)
            self.canvas = tk.Canvas(self.card.inner, bg=COL["bg"], highlightthickness=0, bd=0)
            self.canvas.pack(fill="both", expand=True, pady=(app.S(6), 0))
            # Ligne d'information présente sur les DEUX panneaux : les zones d'image gardent la même taille.
            self.info = tk.Label(self.card.inner, text="", bg=COL["card"], fg=COL["muted"], font=app.f_small,
                                 anchor="w")
            self.info.pack(fill="x", pady=(app.S(6), 0))
            self.view: tuple[float, float, float] | None = None  # (x0, y0, échelle) de l'image affichée
            self.image: np.ndarray | None = None
            self.placeholder, self.placeholder_color = "", COL["muted"]
            self.photo = None
            self._job = None
            self.canvas.bind("<Configure>", lambda e: self._schedule())

        def show_image(self, image: np.ndarray, meta: str = ""):
            self.image, self.placeholder = image, ""
            self.meta.configure(text=meta)
            self._schedule(0)

        def show_message(self, text: str, color: str = COL["muted"], meta: str = ""):
            self.image, self.placeholder, self.placeholder_color = None, text, color
            self.photo = None
            self.meta.configure(text=meta)
            self._schedule(0)

        def _schedule(self, delay=60):
            if self._job is not None:
                self.canvas.after_cancel(self._job)
            self._job = self.canvas.after(delay, self._draw)

        def build_sub(self, sub):
            tk.Label(sub, text="Image brute de la caméra, sans traitement", bg=COL["card"], fg=COL["text"],
                     font=self.app.f_small, anchor="w").pack(fill="x")
            tk.Label(sub, text="Aucune annotation COCO n'est lue", bg=COL["card"], fg=COL["muted"],
                     font=self.app.f_small, anchor="w").pack(fill="x")

        def set_info(self, text: str, color: str = COL["muted"]):
            self.info.configure(text=text, fg=color)

        def _draw(self):
            self._job = None
            self.view = None
            c = self.canvas
            c.delete("all")
            w, h = c.winfo_width(), c.winfo_height()
            if w < 10 or h < 10:
                return
            if self.image is None:
                c.create_text(w / 2, h / 2, text=self.placeholder, fill=self.placeholder_color,
                              font=self.app.f_body, width=max(50, w - self.app.S(60)), justify="center")
                return
            pad = self.app.S(6)
            ih, iw = self.image.shape[:2]
            nw, nh = fit_size(iw, ih, w - 2 * pad, h - 2 * pad)
            if nw < 2 or nh < 2:
                return
            interp = cv2.INTER_AREA if nw < iw else cv2.INTER_LINEAR
            resized = cv2.resize(self.image, (nw, nh), interpolation=interp)
            try:
                self.photo = tk.PhotoImage(data=bgr_to_png_b64(resized), format="png")
            except (ValueError, tk.TclError):
                log.exception("Affichage de l'image impossible")
                c.create_text(w / 2, h / 2, text="Affichage de l'image impossible", fill=COL["occupied"],
                              font=self.app.f_body)
                return
            c.create_image(w / 2, h / 2, image=self.photo, anchor="center")
            self.view = ((w - nw) / 2, (h - nh) / 2, nw / iw)
            self.after_draw()

        def after_draw(self):
            pass

    class ResultPanel(ImagePanel):
        """Panneau d'analyse : IDs optionnels (texte vertical) et survol des places."""

        def __init__(self, parent, app, title):
            super().__init__(parent, app, title)
            self.spots: list = []
            self.scores: dict[str, float] | None = None
            self.threshold: float | None = None
            self.diagnostic = False
            self.hovered = None
            self.polygons: dict | None = None
            self.canvas.bind("<Motion>", self._on_motion)
            self.canvas.bind("<Leave>", lambda e: self._hover(None))

        def build_sub(self, sub):
            """Légende : pastilles aux couleurs de l'aperçu (remplissage léger + bordure nette)."""
            app, S = self.app, self.app.S
            row = tk.Frame(sub, bg=COL["card"])
            row.pack(fill="x")
            for i, (color, text) in enumerate(((COL["free"], "Libre (0)"),
                                               (COL["occupied"], "Occupée (1)"))):
                sw = tk.Canvas(row, width=S(14), height=S(14), bg=COL["card"], highlightthickness=0)
                _rounded_rect(sw, 1, 1, S(13), S(13), S(3), fill=_mix(color, COL["card"], 0.35), outline=color,
                              width=2)
                sw.pack(side="left", padx=(0 if i == 0 else S(18), S(6)))
                tk.Label(row, text=text, bg=COL["card"], fg=COL["text"], font=app.f_small).pack(side="left")
            self.legend_conf = tk.Label(sub, text="· 100 places configurées (parking_auto.json)", bg=COL["card"],
                                        fg=COL["muted"], font=app.f_small, anchor="w")
            self.legend_conf.pack(fill="x")

        def set_spots(self, spots, diagnostic=False, scores=None, threshold=None, polygons=None):
            self.spots, self.scores, self.diagnostic, self.threshold = list(spots), scores, diagnostic, threshold
            self.polygons = polygons
            self._hover(None)

        def clear_spots(self):
            self.spots, self.scores, self.threshold, self.hovered, self.polygons = [], None, None, None, None
            self.set_info("")

        def _to_canvas(self, x, y):
            x0, y0, k = self.view
            return x0 + x * k, y0 + y * k

        def after_draw(self):
            if self.hovered is not None:  # le redessin (IDs, redimensionnement) conserve le surlignage
                self._hover(self.hovered)
            if not self.spots or not self.app.show_ids.get():
                return
            c = self.canvas
            for s in self.spots:
                if self.polygons is not None:
                    pts = np.array(self.polygons[s.id], float)
                    cx, cy = self._to_canvas(pts[:, 0].mean(), pts[:, 1].mean())
                else:
                    x1, y1, x2, y2 = s.bbox
                    cx, cy = self._to_canvas((x1 + x2) / 2, (y1 + y2) / 2)
                c.create_text(cx + 1, cy + 1, text=s.id, angle=90, fill="#000000", font=self.app.f_id, tags="ids")
                c.create_text(cx, cy, text=s.id, angle=90, fill=COL["text"], font=self.app.f_id, tags="ids")

        def _on_motion(self, e):
            if not self.spots or self.view is None:
                return
            x0, y0, k = self.view
            self._hover(spot_at(self.spots, (e.x - x0) / k, (e.y - y0) / k, self.polygons))

        def _hover(self, spot):
            c = self.canvas
            c.delete("hover")
            self.hovered = spot
            if not self.spots:
                return
            if spot is None:
                self.set_info("Survolez une place pour afficher sa prédiction.")
                return
            if self.view is not None:
                if self.polygons is not None:
                    flat = [v for x, y in self.polygons[spot.id] for v in self._to_canvas(x, y)]
                    c.create_polygon(flat, outline=COL["text"], fill="", width=2, tags="hover")
                else:
                    x1, y1, x2, y2 = spot.bbox
                    a, b = self._to_canvas(x1, y1)
                    d, e = self._to_canvas(x2, y2)
                    c.create_rectangle(a, b, d, e, outline=COL["text"], width=2, tags="hover")
            score = self.scores.get(spot.id) if self.scores else None
            text = hover_text(spot, score, self.threshold) + ("   (diagnostic, non validé)" if self.diagnostic else "")
            self.set_info(text, COL["occupied"] if int(spot.label) == 1 else COL["free"])

    class App:
        def __init__(self, root: tk.Tk):
            self.root = root
            self.k = max(1.0, root.winfo_fpixels("1i") / 96.0)
            self.resources: Resources | None = None
            self.load_error = ""
            self.paths: list[Path] = list_demo_images()
            self.labels: list[str] = []
            self.current_path: Path | None = None
            self.current_image: np.ndarray | None = None
            self.outcome: Outcome | None = None
            self.busy = False
            self.token = 0
            self.results: "queue.Queue[tuple[int, Outcome, float]]" = queue.Queue()
            self.diagnostic = tk.BooleanVar(value=False)  # check_view appliqué par défaut
            self.show_ids = tk.BooleanVar(value=False)    # image propre par défaut
            # Version 2 = pipeline v2 + parking_v2_ajuste.json ; Version 1 = pipeline v1 + parking_auto.json.
            self.version = tk.StringVar(value="v2")       # repassé à v1 si models/v2/ est indisponible
            self.scores_queue: "queue.Queue[tuple[int, dict | None]]" = queue.Queue()
            self._setup_window()
            self._setup_fonts()
            self._setup_styles()
            self._build()
            self._load_resources()
            self._populate_images()

        # ---------------------------------------------------------- mise en place
        def S(self, px: float) -> int:
            return int(round(px * self.k))

        def _setup_window(self):
            r = self.root
            r.title("SmartParking - Système de surveillance intelligente de parking")
            r.configure(bg=COL["bg"])
            sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
            w, h = min(self.S(1480), sw - self.S(40)), min(self.S(900), sh - self.S(80))
            r.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 3)}")
            r.minsize(min(self.S(1080), w), min(self.S(640), h))

        def _setup_fonts(self):
            families = set(tkfont.families(self.root))

            def pick(*names):
                return next((n for n in names if n in families), "TkDefaultFont")

            base = pick("Segoe UI Variable Text", "Segoe UI", "Helvetica", "Arial")
            display = pick("Segoe UI Variable Display", "Segoe UI Semibold", "Segoe UI", "Helvetica", "Arial")
            mono = pick("Cascadia Mono", "Consolas", "Courier New")
            self.f_brand = tkfont.Font(family=display, size=19, weight="bold")
            self.f_sub = tkfont.Font(family=base, size=8, weight="bold")
            self.f_body = tkfont.Font(family=base, size=10)
            self.f_small = tkfont.Font(family=base, size=9)
            self.f_caption = tkfont.Font(family=base, size=8, weight="bold")
            self.f_button = tkfont.Font(family=base, size=9, weight="bold")
            self.f_big = tkfont.Font(family=display, size=23, weight="bold")
            self.f_status = tkfont.Font(family=display, size=11, weight="bold")
            self.f_value = tkfont.Font(family=mono, size=10)
            self.f_id = tkfont.Font(family=base, size=6, weight="bold")

        def _setup_styles(self):
            style = ttk.Style(self.root)
            style.theme_use("clam")
            style.configure("Dark.TCombobox", fieldbackground=COL["bg"], background=COL["border"],
                            foreground=COL["text"], arrowcolor=COL["text"], bordercolor=COL["border"],
                            lightcolor=COL["bg"], darkcolor=COL["bg"], padding=(self.S(8), self.S(5)),
                            selectbackground=COL["bg"], selectforeground=COL["text"])
            style.map("Dark.TCombobox",
                      fieldbackground=[("readonly", COL["bg"]), ("disabled", COL["card"])],
                      foreground=[("disabled", COL["muted"]), ("readonly", COL["text"])],
                      background=[("active", COL["info"]), ("disabled", COL["card"])],
                      arrowcolor=[("disabled", COL["border"])],
                      bordercolor=[("focus", COL["info"]), ("active", COL["info"])],
                      selectbackground=[("readonly", COL["bg"])], selectforeground=[("readonly", COL["text"])])
            self.root.option_add("*TCombobox*Listbox.background", COL["card"])
            self.root.option_add("*TCombobox*Listbox.foreground", COL["text"])
            self.root.option_add("*TCombobox*Listbox.selectBackground", COL["border"])
            self.root.option_add("*TCombobox*Listbox.selectForeground", COL["text"])
            self.root.option_add("*TCombobox*Listbox.font", self.f_body)
            style.configure("Dark.TCheckbutton", background=COL["card"], foreground=COL["text"], font=self.f_small,
                            indicatorbackground=COL["bg"], indicatorforeground=COL["bg"],
                            indicatormargin=(0, 0, self.S(6), 0), focuscolor=COL["card"], padding=0)
            style.map("Dark.TCheckbutton", background=[("active", COL["card"])],
                      foreground=[("disabled", COL["muted"])],
                      indicatorbackground=[("disabled", COL["card"]), ("selected", COL["occupied"]),
                                           ("active", COL["border"])])
            style.configure("Dark.Horizontal.TProgressbar", troughcolor=COL["card"], background=COL["info"],
                            bordercolor=COL["card"], lightcolor=COL["info"], darkcolor=COL["info"],
                            thickness=self.S(4))

        # ---------------------------------------------------------- construction
        def _build(self):
            S = self.S
            outer = tk.Frame(self.root, bg=COL["bg"])
            outer.pack(fill="both", expand=True, padx=S(20), pady=(S(14), S(10)))
            outer.columnconfigure(0, weight=1)
            outer.rowconfigure(2, weight=1)
            self._build_header(outer).grid(row=0, column=0, sticky="ew")
            self._build_controls(outer).grid(row=1, column=0, sticky="ew", pady=(S(12), S(12)))
            body = tk.Frame(outer, bg=COL["bg"])
            body.grid(row=2, column=0, sticky="nsew")
            body.columnconfigure(0, weight=1, uniform="panel")
            body.columnconfigure(1, weight=1, uniform="panel")
            body.columnconfigure(2, weight=0, minsize=S(330))
            body.rowconfigure(0, weight=1)
            self.panel_orig = ImagePanel(body, self, "IMAGE ORIGINALE")
            self.panel_orig.card.grid(row=0, column=0, sticky="nsew", padx=(0, S(10)))
            self.panel_res = ResultPanel(body, self, "ANALYSE SMARTPARKING")
            self.panel_res.card.grid(row=0, column=1, sticky="nsew", padx=(0, S(14)))
            self._build_sidebar(body).grid(row=0, column=2, sticky="nsew")
            self._build_footer(outer).grid(row=3, column=0, sticky="ew", pady=(S(8), 0))

        def _build_header(self, parent):
            S = self.S
            head = tk.Frame(parent, bg=COL["bg"])
            logo = tk.Canvas(head, width=S(46), height=S(46), bg=COL["bg"], highlightthickness=0)
            _rounded_rect(logo, 2, 2, S(44), S(44), S(11), fill=COL["card"], outline=COL["free"], width=2)
            logo.create_text(S(23), S(24), text="P", fill=COL["free"], font=self.f_brand)
            logo.pack(side="left", padx=(0, S(14)))
            titles = tk.Frame(head, bg=COL["bg"])
            titles.pack(side="left")
            tk.Label(titles, text="SMARTPARKING", bg=COL["bg"], fg=COL["text"], font=self.f_brand).pack(anchor="w")
            line = tk.Frame(titles, bg=COL["bg"])
            line.pack(anchor="w")
            tk.Label(line, text="SYSTÈME DE SURVEILLANCE INTELLIGENTE DE PARKING", bg=COL["bg"], fg=COL["info"],
                     font=self.f_sub).pack(side="left")
            tk.Label(line, text="   |   Analyse automatique de l'occupation des places", bg=COL["bg"],
                     fg=COL["muted"], font=self.f_small).pack(side="left")
            self.pill = tk.Canvas(head, width=S(250), height=S(34), bg=COL["bg"], highlightthickness=0)
            self.pill.pack(side="right")
            return head

        def _set_pill(self, text: str, color: str):
            c, S = self.pill, self.S
            c.delete("all")
            w, h = int(c["width"]), int(c["height"])
            _rounded_rect(c, 1, 1, w - 2, h - 2, h / 2 - 1, fill=COL["card"], outline=COL["border"], width=1)
            c.create_oval(S(14), h / 2 - S(5), S(24), h / 2 + S(5), fill=color, outline=color)
            c.create_text(S(34), h / 2, text=text, fill=COL["text"], font=self.f_caption, anchor="w")

        def _build_controls(self, parent):
            S = self.S
            card = RoundedCard(parent, self, height=S(88), pad=10)
            bar = tk.Frame(card.inner, bg=COL["card"])
            bar.pack(fill="x")
            opts = tk.Frame(card.inner, bg=COL["card"])
            opts.pack(fill="x", pady=(S(6), 0))
            tk.Label(bar, text="IMAGE", bg=COL["card"], fg=COL["muted"], font=self.f_caption).pack(
                side="left", padx=(S(4), S(8)))
            self.combo = ttk.Combobox(bar, style="Dark.TCombobox", state="readonly", width=27, font=self.f_body)
            self.combo.pack(side="left")
            self.combo.bind("<<ComboboxSelected>>", lambda e: self._on_combo())
            self.btn_browse = PillButton(bar, self, "Choisir une image...", self._on_browse, "secondary", 160, 34)
            self.btn_browse.pack(side="left", padx=(S(10), S(24)))
            self.seg = Segmented(bar, self, (("v2", "Version 2 (Améliorée)"), ("v1", "Version 1 (Initiale)")),
                                 self.version, self._on_version_toggle, width=320, height=34)
            self.seg.pack(side="left")
            self.chk = ttk.Checkbutton(opts, text="Mode diagnostic : contourner check_view",
                                       variable=self.diagnostic, style="Dark.TCheckbutton",
                                       command=self._on_diagnostic_toggle, takefocus=False)
            self.chk.pack(side="left", padx=(S(4), 0))
            self.chk_ids = ttk.Checkbutton(opts, text="Afficher les IDs", variable=self.show_ids,
                                           style="Dark.TCheckbutton", command=self._on_ids_toggle, takefocus=False)
            self.chk_ids.pack(side="left", padx=(S(28), 0))
            self.btn_save = PillButton(bar, self, "ENREGISTRER LE RÉSULTAT", self._on_save, "secondary", 200, 34)
            self.btn_save.pack(side="right")
            self.btn_analyse = PillButton(bar, self, "ANALYSER", self._on_analyse, "primary", 140, 34)
            self.btn_analyse.pack(side="right", padx=(0, S(14)))
            self.root.bind("<Return>", lambda e: self._on_analyse())
            return card

        def _build_sidebar(self, parent):
            S = self.S
            side = tk.Frame(parent, bg=COL["bg"])
            side.columnconfigure(0, weight=1)

            # --- statut du contrôle de cadrage
            side.rowconfigure(3, weight=1)
            self.status_card = RoundedCard(side, self, pad=12)
            self.status_card.grid(row=0, column=0, sticky="ew")
            inner = self.status_card.inner
            tk.Label(inner, text="CONTRÔLE DE CADRAGE (check_view)", bg=COL["card"], fg=COL["muted"],
                     font=self.f_caption).pack(anchor="w")
            row = tk.Frame(inner, bg=COL["card"])
            row.pack(anchor="w", fill="x", pady=(S(6), S(2)))
            self.status_dot = tk.Canvas(row, width=S(12), height=S(12), bg=COL["card"], highlightthickness=0)
            self.status_dot.pack(side="left", padx=(0, S(8)))
            self.status_title = tk.Label(row, text="", bg=COL["card"], fg=COL["text"], font=self.f_status,
                                         justify="left", anchor="w", wraplength=S(270))
            self.status_title.pack(side="left")
            self.status_detail = tk.Label(inner, text="", bg=COL["card"], fg=COL["muted"], font=self.f_small,
                                          justify="left", anchor="w", wraplength=S(290))
            self.status_detail.pack(anchor="w", fill="x")

            # --- cartes statistiques
            stats = tk.Frame(side, bg=COL["bg"])
            stats.grid(row=1, column=0, sticky="ew", pady=(S(10), 0))
            self.stat_values = {}
            for i, (key, title, color) in enumerate((("libres", "PLACES LIBRES", COL["free"]),
                                                     ("occupees", "PLACES OCCUPÉES", COL["occupied"]),
                                                     ("total", "TOTAL DES PLACES", COL["text"]))):
                stats.columnconfigure(i, weight=1, uniform="stat")
                card = RoundedCard(stats, self, height=S(72), pad=9)
                card.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else S(8), 0))
                tk.Label(card.inner, text=title, bg=COL["card"], fg=COL["muted"], font=self.f_caption,
                         wraplength=S(84), justify="left").pack(anchor="w")
                value = tk.Label(card.inner, text="—", bg=COL["card"], fg=color, font=self.f_big)
                value.pack(anchor="w", side="bottom")
                self.stat_values[key] = (value, color)

            # --- taux d'occupation
            occ = RoundedCard(side, self, height=S(54), pad=9)
            occ.grid(row=2, column=0, sticky="ew", pady=(S(10), 0))
            top = tk.Frame(occ.inner, bg=COL["card"])
            top.pack(fill="x")
            tk.Label(top, text="TAUX D'OCCUPATION PRÉDIT", bg=COL["card"], fg=COL["muted"],
                     font=self.f_caption).pack(side="left")
            self.occ_label = tk.Label(top, text="—", bg=COL["card"], fg=COL["text"], font=self.f_status)
            self.occ_label.pack(side="right")
            self.occ_bar = tk.Canvas(occ.inner, height=S(10), bg=COL["card"], highlightthickness=0)
            self.occ_bar.pack(fill="x", pady=(S(6), 0))
            self.occ_ratio: float | None = None
            self.occ_bar.bind("<Configure>", lambda e: self._draw_occ())

            # --- modèle et performance
            perf = RoundedCard(side, self, pad=12)
            perf.grid(row=3, column=0, sticky="nsew", pady=(S(10), 0))
            head = tk.Frame(perf.inner, bg=COL["card"])
            head.pack(fill="x")
            tk.Label(head, text="MODÈLE & PERFORMANCE", bg=COL["card"], fg=COL["muted"],
                     font=self.f_caption).pack(side="left")
            self.perf_test = tk.Label(head, text="", bg=COL["card"], fg=COL["info"], font=self.f_caption)
            self.perf_test.pack(side="right")
            grid = tk.Frame(perf.inner, bg=COL["card"])
            grid.pack(fill="both", expand=True, pady=(S(6), 0))
            self.perf_values = {}
            items = (("mode", "PIPELINE"), ("C", "C"), ("seuil", "SEUIL SVM"),
                     ("extraction", "DESCRIPTEURS"), ("svm", "SVM"), ("total", "TOTAL"))
            for i, (key, title) in enumerate(items):
                r, c = divmod(i, 3)
                grid.columnconfigure(c, weight=1, uniform="perf")
                cell = tk.Frame(grid, bg=COL["card"])
                cell.grid(row=r, column=c, sticky="w", pady=(0, S(6)))
                tk.Label(cell, text=title, bg=COL["card"], fg=COL["muted"], font=self.f_caption).pack(anchor="w")
                v = tk.Label(cell, text="—", bg=COL["card"], fg=COL["info"], font=self.f_value)
                v.pack(anchor="w")
                self.perf_values[key] = v
            return side

        def _build_footer(self, parent):
            S = self.S
            foot = tk.Frame(parent, bg=COL["bg"])
            self.progress = ttk.Progressbar(foot, style="Dark.Horizontal.TProgressbar", mode="indeterminate",
                                            length=S(160))
            self.busy_label = tk.Label(foot, text="", bg=COL["bg"], fg=COL["info"], font=self.f_caption)
            self.busy_label.pack(side="right")  # placé avant la note : jamais masqué par elle
            self.foot_note = tk.Label(
                foot, text="Seules les 100 places configurées dans parking_auto.json sont analysées "
                           "(zones du haut/bords hors config).    "
                           "Prédictions du modèle, pas une vérité terrain.",
                bg=COL["bg"], fg=COL["muted"], font=self.f_small, anchor="w")
            self.foot_note.pack(side="left", fill="x", expand=True)
            return foot

        # ---------------------------------------------------------- état
        def _load_resources(self):
            try:
                self.resources = load_resources(ROOT)
            except Exception as exc:  # message lisible pour le jury, détail dans la console
                log.exception("Chargement des ressources impossible")
                self.resources = None
                self.load_error = (f"Modèle ou configuration indisponible ({type(exc).__name__}). "
                                   "Vérifiez models/ et configs/ ; le détail est dans la console.")
            if self.resources is not None:
                self._set_pill("SYSTÈME OPÉRATIONNEL", COL["free"])
                if not self.resources.has_v2:
                    self.version.set("v1")
                    log.warning(self.resources.v2_error)
                self.seg.set_disabled([] if self.resources.has_v2 else ["v2"])
                self._show_model_info()
            else:
                self.version.set("v1")
                self.seg.set_disabled(["v1", "v2"], locked=True)
                self._set_pill("CHARGEMENT ÉCHOUÉ", COL["occupied"])
            self._refresh_controls()

        def _show_model_info(self):
            """Valeurs fixes du pipeline sélectionné, lues dans son model_info.json."""
            res = self.resources
            if res is None:
                return
            if self.version.get() == "v2" and res.has_v2:
                info, name, seuil = res.info_v2, "v2 ellipse", _signed(res.threshold_v2)
            else:
                info, name, seuil = res.info, f"v1 {res.mode}", "0 (défaut)"
            self.perf_values["mode"].configure(text=name)
            self.perf_values["C"].configure(text=f"{float(info['C']):g}")
            self.perf_values["seuil"].configure(text=seuil)
            acc = info.get("test", {}).get("accuracy")
            self.perf_test.configure(text=f"TEST (ÉVAL. UNIQUE) {fr_number(acc * 100, 2)} %" if acc is not None
                                     else "TEST (ÉVAL. UNIQUE) —")
            self._sync_config()

        def _populate_images(self):
            self.labels = [self._label_for(p) for p in self.paths]
            self.combo.configure(values=self.labels)
            if not self.paths:
                self.panel_orig.show_message("Aucune image dans demo_images/train/.\n"
                                             "Utilisez « Choisir une image... ».")
                self._reset_results()
                return
            ref = self._reference_path()
            index = self.paths.index(ref) if ref in self.paths else 0
            self.combo.current(index)
            self._select(self.paths[index])

        def _reference_path(self) -> Path | None:
            if self.resources is None:
                return None
            return (DATASET_DIR / self.resources.config.reference_image).resolve()

        def _label_for(self, path: Path) -> str:
            label = display_name(path)
            if self.resources is not None and path.resolve() == self._reference_path():
                label += "   (référence)"
            return label

        def _refresh_controls(self):
            ready = self.resources is not None and self.current_image is not None and not self.busy
            self.btn_analyse.set_enabled(ready)
            self.btn_save.set_enabled(not self.busy and self.outcome is not None and self.outcome.has_predictions)
            self.btn_browse.set_enabled(not self.busy)
            self.combo.configure(state="disabled" if self.busy else "readonly")
            self.chk.state(["disabled"] if self.busy else ["!disabled"])
            self.chk_ids.state(["disabled"] if self.busy else ["!disabled"])
            if self.resources is not None:
                self.seg.set_disabled([] if self.resources.has_v2 else ["v2"], locked=self.busy)
                self._sync_config()

        def _effective_config(self) -> str:
            """Version 1 : parking_auto.json. Version 2 : parking_complet.json (toutes les places visibles)."""
            return effective_config(self.resources, self.version.get())

        def _sync_config(self):
            """Met la légende et la note en accord avec la version choisie."""
            res = self.resources
            effective = self._effective_config()
            if effective == "complet":
                n = len(res.config_complet.regions)
                legend = f"· {n} places configurées (parking_complet.json, dont {n - 100} hors protocole)"
                note = (f"Toutes les places visibles ({n}) de parking_complet.json sont analysées ; P101-P{n:03d} "
                        "sont hors protocole (jamais vues à l'entraînement, aucune vérité terrain).")
            else:
                fichier = CONFIG_FILES[effective]
                legend = ("· 100 places configurées (parking_v2_ajuste.json, polygones recalés au sol)"
                          if effective == "v2" else "· 100 places configurées (parking_auto.json)")
                note = (f"Seules les 100 places configurées dans {fichier} sont analysées "
                        "(zones du haut/bords hors config).    Prédictions du modèle, pas une vérité terrain.")
            self.panel_res.legend_conf.configure(text=legend)
            self.foot_note.configure(text=note)

        def _set_status(self, title: str, detail: str, color: str):
            S = self.S
            self.status_dot.delete("all")
            self.status_dot.create_oval(1, 1, S(11), S(11), fill=color, outline=color)
            self.status_title.configure(text=title, fg=color if color != COL["muted"] else COL["text"])
            self.status_detail.configure(text=detail)
            self.status_card.set_outline(color if color != COL["muted"] else COL["border"])
            self.status_card.fit_content()

        def _draw_occ(self):
            c, S = self.occ_bar, self.S
            c.delete("all")
            w, h = c.winfo_width(), c.winfo_height()
            if w < 10:
                return
            _rounded_rect(c, 0, 0, w - 1, h - 1, h / 2, fill=COL["bg"], outline=COL["border"])
            if self.occ_ratio is not None and self.occ_ratio > 0:
                _rounded_rect(c, 0, 0, max(h, (w - 1) * self.occ_ratio), h - 1, h / 2,
                              fill=COL["occupied"], outline=COL["occupied"])

        def _reset_results(self, message: str | None = None):
            """Efface toute prédiction affichée (changement d'image, de mode, erreur, nouvelle analyse)."""
            self.token += 1  # invalide un éventuel résultat en cours de calcul
            self.outcome = None
            for value, _ in self.stat_values.values():
                value.configure(text="—")
            for key in ("extraction", "svm", "total"):
                self.perf_values[key].configure(text="—")
            self.occ_ratio = None
            self.occ_label.configure(text="—")
            self._draw_occ()
            self.panel_res.clear_spots()
            if self.resources is None:
                self.panel_res.show_message(self.load_error, COL["occupied"])
                self._set_status("SYSTÈME INDISPONIBLE", self.load_error, COL["occupied"])
            else:
                self.panel_res.show_message(message or "Prêt pour l'analyse.\nCliquez sur ANALYSER.")
                if self.diagnostic.get():
                    self._set_status("MODE DIAGNOSTIC ARMÉ",
                                     "check_view sera exécuté pour information mais ne bloquera pas l'analyse. "
                                     "Le résultat ne sera pas une démonstration validée.", COL["info"])
                else:
                    self._set_status("EN ATTENTE D'ANALYSE",
                                     "check_view sera appliqué : une vue refusée ne produit aucune prédiction.",
                                     COL["muted"])
            self._refresh_controls()

        # ---------------------------------------------------------- actions
        def _select(self, path: Path):
            self.current_path, self.current_image = path, None
            try:
                self.current_image = read_image(path)
            except (OSError, ValueError) as exc:
                log.exception("Lecture de l'image impossible : %s", path)
                self.panel_orig.show_message("Image illisible.\nChoisissez un autre fichier JPG ou PNG.",
                                             COL["occupied"], meta=path.name)
                self._reset_results("Aucune analyse : l'image sélectionnée est illisible.")
                messagebox.showerror("Image illisible", f"Impossible de lire « {path.name} ».\n\n{exc}",
                                     parent=self.root)
                return
            h, w = self.current_image.shape[:2]
            self.panel_orig.show_image(self.current_image, meta=f"{display_name(path)}   {w} x {h} px")
            name = path.name if len(path.name) <= 46 else path.name[:43] + "…"
            self.panel_orig.set_info(f"Fichier : {name}")
            self._reset_results()

        def _on_combo(self):
            i = self.combo.current()
            if 0 <= i < len(self.paths):
                self._select(self.paths[i])

        def _on_browse(self):
            if self.busy:
                return
            name = filedialog.askopenfilename(
                parent=self.root, title="Choisir une image de parking", initialdir=str(DEMO_DIR),
                filetypes=[("Images JPG / PNG", "*.jpg *.jpeg *.png"), ("Tous les fichiers", "*.*")])
            if not name:
                return
            path = Path(name).resolve()
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                messagebox.showerror("Format non pris en charge", "Choisissez une image JPG ou PNG.",
                                     parent=self.root)
                return
            if path not in [p.resolve() for p in self.paths]:
                self.paths.append(path)
                self.labels.append(f"Fichier : {path.name}")
                self.combo.configure(values=self.labels)
            index = [p.resolve() for p in self.paths].index(path)
            self.combo.current(index)
            self._select(self.paths[index])

        def _on_diagnostic_toggle(self):
            # Le résultat affiché correspondait à l'autre mode : il est effacé pour rester cohérent.
            had_result = self.outcome is not None
            if self.diagnostic.get():
                log.warning("Mode diagnostic activé : check_view ne bloquera pas l'analyse.")
            self._reset_results("Mode modifié : le résultat précédent a été effacé.\nCliquez sur ANALYSER."
                                if had_result else None)

        def _on_version_toggle(self):
            had_result = self.outcome is not None
            log.info("Version sélectionnée : %s", self.version.get())
            self._show_model_info()
            self._reset_results("Version modifiée : le résultat précédent a été effacé.\nCliquez sur ANALYSER."
                                if had_result else None)

        def _on_ids_toggle(self):
            self.panel_res._schedule(0)  # simple redessin : aucune prédiction n'est recalculée

        def _on_analyse(self):
            if self.busy:
                return
            if self.resources is None:
                messagebox.showerror("Système indisponible", self.load_error, parent=self.root)
                return
            if self.current_image is None:
                messagebox.showinfo("Aucune image", "Sélectionnez d'abord une image valide.", parent=self.root)
                return
            self._reset_results("ANALYSE EN COURS...")
            self.busy = True
            token, image, diagnostic = self.token, self.current_image.copy(), bool(self.diagnostic.get())
            version = self.version.get()
            config = self._effective_config()
            self._set_status("ANALYSE EN COURS...",
                             "Cadrage sur zones statiques et recalage, HOG + LBP à masque elliptique, SVM à seuil."
                             if version == "v2" else "Contrôle de cadrage, extraction HOG + LBP, classification SVM.",
                             COL["info"])
            self._set_pill("ANALYSE EN COURS...", COL["info"])
            self.busy_label.configure(text="ANALYSE EN COURS...")
            self.progress.pack(side="right", padx=(0, self.S(10)), before=self.foot_note)
            self.progress.start(12)
            self._refresh_controls()

            def worker():
                t0 = time.perf_counter()
                try:
                    outcome = analyse(self.resources, image, diagnostic, version, config)
                except Exception as exc:  # garde-fou : jamais de prédiction partielle
                    log.exception("Échec inattendu de l'analyse")
                    outcome = Outcome("erreur", f"L'analyse a échoué ({type(exc).__name__}). "
                                                "Le détail est dans la console.")
                self.results.put((token, outcome, (time.perf_counter() - t0) * 1000))

            threading.Thread(target=worker, daemon=True).start()
            self.root.after(50, self._poll)

        def _poll(self):
            try:
                token, outcome, wall_ms = self.results.get_nowait()
            except queue.Empty:
                self.root.after(50, self._poll)
                return
            self.busy = False
            self.progress.stop()
            self.progress.pack_forget()
            self.busy_label.configure(text="")
            self._set_pill("SYSTÈME OPÉRATIONNEL", COL["free"])
            if token != self.token:  # résultat obsolète (image ou mode changés entre-temps)
                self._refresh_controls()
                return
            self._apply(outcome, wall_ms)

        def _apply(self, o: Outcome, wall_ms: float):
            log.info("Analyse %s : statut=%s libres=%s occupees=%s total=%s (%.0f ms)",
                     self.current_path, o.statut, o.libres, o.occupees, o.total, wall_ms)
            if not o.has_predictions:
                if o.statut == "refusee":
                    self._reset_results("Analyse refusée par le contrôle de cadrage.\n"
                                        "Aucune prédiction n'est affichée pour cette vue.")
                    self._set_status("CADRAGE REFUSÉ", f"Raison : {o.message}", COL["occupied"])
                else:
                    self._reset_results("Analyse impossible.\nAucune prédiction n'est affichée.")
                    self._set_status("ANALYSE IMPOSSIBLE", o.message, COL["occupied"])
                return
            self.outcome = o
            for key in ("libres", "occupees", "total"):
                value, color = self.stat_values[key]
                value.configure(text=str(getattr(o, key)))
            self.perf_values["extraction"].configure(text=f"{fr_number(o.extraction_ms)} ms")
            self.perf_values["svm"].configure(text=f"{fr_number(o.svm_ms, 2)} ms")
            self.perf_values["total"].configure(text=f"{fr_number(o.extraction_ms + o.svm_ms)} ms")
            self.occ_ratio = o.occupees / o.total if o.total else None
            self.occ_label.configure(text=f"{fr_number(self.occ_ratio * 100, 0)} %" if o.total else "—")
            self._draw_occ()
            name = display_name(self.current_path) if self.current_path else ""
            if o.config == "complet":   # le recalage est détaillé dans la carte de cadrage
                tag = f"VERSION 2 · {o.total} PLACES"
            elif o.version == "v2":
                tag = "VERSION 2 · RECALÉE" if (o.check or {}).get("recale") else "VERSION 2"
            else:
                tag = "VERSION 1"
            if o.statut == "acceptee":
                chk = o.check or {}
                if o.version == "v2":
                    title = "CADRAGE ACCEPTÉ ET RECALÉ"
                    detail = (f"{chk.get('inliers', '?')} points statiques cohérents sur {chk.get('matches', '?')} · "
                              f"dérive corrigée {fr_number(chk.get('max_corner_shift_px', 0), 2)} px (warpAffine) · "
                              f"résidu médian {fr_number(chk.get('median_residual_px', 0), 2)} px")
                else:
                    title = "CADRAGE ACCEPTÉ"
                    detail = (f"{chk.get('inliers', '?')} points cohérents sur {chk.get('matches', '?')} "
                              f"correspondances · déplacement max {fr_number(chk.get('max_corner_shift_px', 0), 2)} px"
                              f" · résidu médian {fr_number(chk.get('median_residual_px', 0), 2)} px")
                self._set_status(title, detail, COL["free"])
                self.panel_res.set_spots(o.spots, scores=o.scores, threshold=o.threshold, polygons=o.polygons)
                self.panel_res.show_image(o.preview, meta=f"{name}   {tag}")
            else:
                chk = o.check or {}
                if chk.get("verdict_informatif") == "refuse":
                    detail = f"check_view (informatif) : refusé. Raison : {chk.get('raison', '?')}"
                else:
                    detail = "check_view (informatif) : accepté. Résultat non validé."
                self._set_status("MODE DIAGNOSTIC — CONTRÔLE CONTOURNÉ", detail, COL["info"])
                self.panel_res.set_spots(o.spots, diagnostic=True, scores=o.scores, threshold=o.threshold,
                                         polygons=o.polygons)
                self.panel_res.show_image(o.preview, meta=f"{name}   {tag.split(' · ')[0]} · DIAGNOSTIC")
            self._refresh_controls()
            if o.scores is None:  # v1 : scores calculés en arrière-plan ; v2 : déjà fournis par le pipeline
                self._start_scores(self.token, o.spots)

        def _start_scores(self, token: int, spots):
            """Scores SVM pour le survol, calculés en arrière-plan après l'affichage du résultat."""
            resources = self.resources

            def worker():
                try:
                    scores = decision_scores(resources, spots)
                except Exception:  # informatif seulement : jamais bloquant
                    log.exception("Scores SVM indisponibles")
                    scores = None
                self.scores_queue.put((token, scores))

            threading.Thread(target=worker, daemon=True).start()
            self.root.after(100, self._poll_scores)

        def _poll_scores(self):
            try:
                token, scores = self.scores_queue.get_nowait()
            except queue.Empty:
                self.root.after(100, self._poll_scores)
                return
            if token == self.token and self.outcome is not None:
                self.panel_res.scores = scores

        def _on_save(self):
            o, res = self.outcome, self.resources
            if self.busy or o is None or not o.has_predictions or res is None:
                messagebox.showinfo("Rien à enregistrer",
                                    "Lancez d'abord une analyse acceptée (ou un diagnostic).", parent=self.root)
                return
            stem = (self.current_path.stem.split("_jpg.rf.")[0] if self.current_path else "resultat")
            suffix = f"_{o.version}_conf{o.config}" + ("_diagnostic" if o.statut == "diagnostic" else "_analyse")
            ARTIFACTS_DIR.mkdir(exist_ok=True)
            name = filedialog.asksaveasfilename(
                parent=self.root, title="Enregistrer le résultat", initialdir=str(ARTIFACTS_DIR),
                initialfile=f"{stem}{suffix}.png", defaultextension=".png", filetypes=[("Image PNG", "*.png")])
            if not name:
                return
            target = Path(name).resolve()
            protected = [(ROOT / d).resolve() for d in ("data", "demo_images", "models", "configs")]
            if any(target.parent == p or p in target.parents for p in protected):
                messagebox.showerror("Emplacement protégé",
                                     "Choisissez un dossier hors de data/, demo_images/, models/ et configs/ "
                                     "(par exemple artifacts/).", parent=self.root)
                return
            try:
                ok, buffer = cv2.imencode(".png", o.rendered)
                if not ok:
                    raise ValueError("encodage PNG impossible")
                target.write_bytes(buffer.tobytes())
                report = outcome_report(o, self.current_path, res)
                target.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                       encoding="utf-8")
            except (OSError, ValueError) as exc:
                log.exception("Enregistrement impossible")
                messagebox.showerror("Enregistrement impossible", f"Le fichier n'a pas pu être écrit.\n\n{exc}",
                                     parent=self.root)
                return
            messagebox.showinfo("Résultat enregistré",
                                f"Image : {target.name}\nRapport : {target.with_suffix('.json').name}\n\n"
                                f"Dossier : {target.parent}", parent=self.root)

    try:  # rendu net sur les écrans haute densité de Windows
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    root = tk.Tk()
    App(root)
    root.mainloop()


def main() -> None:  # pragma: no cover - point d'entrée graphique
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")
    run_app()


if __name__ == "__main__":  # pragma: no cover
    main()
