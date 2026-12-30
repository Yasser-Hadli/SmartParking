"""Pipeline V3 complet : image -> validation -> qualité -> cadrage -> 256 places -> SVM -> incertitude -> bilan.

    image d'entrée (JPG/PNG, n'importe quelle taille)
      1. validation du format       : lisible, 3 canaux, taille minimale, proportions connues (16:9 ou carré
                                      640×640 Roboflow) ; ramenée en 1280×720
      2. qualité                    : luminosité, contraste, netteté (seuils calibrés, models/v3/model_info.json)
      3. cadrage                    : ORB sur les zones statiques (hors des 256 places) + recalage affine, en
                                      1280×720 après égalisation CLAHE (seuils de la V2 transposés à l'échelle 1280)
      4. places                     : configs/parking_v3_256.json — 'verifiee' (P001–P100, XML),
                                      'estimee' (P101+ contrôlées automatiquement), 'non_fiable' (jamais classée)
      5. descripteurs + SVM         : variante retenue en Phase 3 (model_info["variante"])
      6. incertitude                : |score - seuil| < marge -> « incertaine » ; pour une place 'estimee',
                                      désaccord avec le signal « fond vide » -> « incertaine »
      7. bilan                      : libres / occupées / incertaines / non fiables, taux d'occupation

Aucune annotation n'est lue à l'inférence. V1 et V2 ne sont ni importées pour être modifiées, ni remplacées.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from smartparking import dataset_v3 as D
from smartparking.classifier import load_pipeline, sha256
from smartparking.geometrie_v3 import evidence, gradient, local_ratio
from smartparking.localization import Configuration, parse_config
from smartparking.pipeline_v2 import static_mask

ROOT = Path(__file__).resolve().parents[1]
MODELS_V3 = ROOT / "models" / "v3"
CONFIG_256 = ROOT / "configs" / "parking_v3_256.json"
WORK_W, WORK_H = 1280, 720
CHECK = 640
MIN_W, MIN_H = 320, 180
ASPECTS = (16 / 9, 1.0)
ASPECT_TOL = 0.12
ETATS = ("libre", "occupee", "incertaine", "non_fiable")


class ImageRejetee(ValueError):
    """Refus explicite : ``etape`` = format | qualite | cadrage ; le message est destiné à l'utilisateur."""

    def __init__(self, etape: str, message: str, details: dict | None = None):
        super().__init__(message)
        self.etape, self.message, self.details = etape, message, details or {}


# ============================================================== 1. format
def normalize_input(image: np.ndarray) -> tuple[np.ndarray, dict]:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ImageRejetee("format", "Image vide ou illisible.")
    if image.dtype != np.uint8:
        raise ImageRejetee("format", f"Type de pixels non pris en charge ({image.dtype}).")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.ndim != 3 or image.shape[2] != 3:
        raise ImageRejetee("format", "Image couleur ou niveaux de gris attendue.")
    h, w = image.shape[:2]
    if w < MIN_W or h < MIN_H:
        raise ImageRejetee("format", f"Image trop petite ({w}×{h}) : au moins {MIN_W}×{MIN_H} pixels.")
    aspect = w / h
    if not any(abs(aspect - a) / a <= ASPECT_TOL for a in ASPECTS):
        raise ImageRejetee("format", f"Proportions inattendues ({w}×{h}) : la caméra du parking produit "
                                     "des images 16:9 (1280×720) ou leur export carré 640×640.")
    info = dict(largeur_origine=w, hauteur_origine=h, redimensionnee=(w, h) != (WORK_W, WORK_H),
                resolution_inferieure=w < WORK_W)
    if (w, h) != (WORK_W, WORK_H):
        image = cv2.resize(image, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA if w > WORK_W else cv2.INTER_LINEAR)
    return image, info


# ============================================================== 2. qualité
def quality_metrics(image_1280: np.ndarray) -> dict:
    """Mesurées en 640×640 (même échelle pour les images natives et les exports Roboflow)."""
    g = cv2.cvtColor(cv2.resize(image_1280, (CHECK, CHECK), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return dict(luminosite=float(g.mean()), contraste=float(g.std()),
                nettete=float(cv2.Laplacian(g, cv2.CV_64F).var()))


def quality_verdict(m: dict, seuils: dict) -> tuple[str, list[str]]:
    """'ok' | 'avertissement' | 'rejet' + messages. seuils[k] = {'rejet': v, 'avertissement': v}."""
    noms = dict(luminosite="trop sombre", contraste="contraste trop faible", nettete="image floue")
    rejets, avert = [], []
    for k, label in noms.items():
        s = seuils.get(k)
        if not s:
            continue
        if s.get("rejet") is not None and m[k] < s["rejet"]:
            rejets.append(f"{label.capitalize()} ({k} {m[k]:.1f} < {s['rejet']:.1f}) : analyse non fiable.")
        elif s.get("avertissement") is not None and m[k] < s["avertissement"]:
            avert.append(f"{label.capitalize()} ({k} {m[k]:.1f}, inhabituel) : résultats à interpréter avec prudence.")
    statut = "rejet" if rejets else "avertissement" if avert else "ok"
    return statut, rejets + avert                    # la cause du refus est toujours citée en premier


# ============================================================== 3. configuration et cadrage
@dataclass
class PlaceGeo:
    id: str
    polygon: np.ndarray          # 1280×720
    fiabilite: str               # verifiee | estimee | non_fiable
    motif: str = ""


def load_places_v3(path: Path = CONFIG_256) -> list[PlaceGeo]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    parse_config(data)                                     # contrôles de format standard du projet
    if (data["reference"]["width"], data["reference"]["height"]) != (WORK_W, WORK_H):
        raise ValueError("La configuration V3 doit être en 1280×720.")
    out = []
    for r in data["regions"]:
        if r.get("fiabilite") not in ("verifiee", "estimee", "non_fiable"):
            raise ValueError(f"{r['id']} : niveau de fiabilité manquant ou inconnu")
        out.append(PlaceGeo(r["id"], np.asarray(r["points"], float), r["fiabilite"], r.get("motif", "")))
    return out


def _config(places: Sequence[PlaceGeo], resolution: str) -> Configuration:
    w, h = D.RESOLUTIONS[resolution]
    return parse_config(dict(reference=dict(camera_id="pklot_pucpr", image="-", width=w, height=h),
                             regions=[dict(id=p.id, type="polygon", points=D.scale_polygon(p.polygon, resolution))
                                      for p in places]))


def _to_640(image_1280: np.ndarray) -> np.ndarray:
    return cv2.resize(image_1280, (CHECK, CHECK), interpolation=cv2.INTER_AREA)


# Cadrage V3 (choisi sur la sélection Train seulement : 135/141 images acceptées contre 89 avec le contrôle
# V2 en 640×640 ; caméras déplacées synthétiques de 50 px / 3° et « autre vue » toujours refusées).
# Seuils V2 transposés en 1280 px : tolérance RANSAC 2 -> 4 px, résidu 2 -> 4 px, déplacement 12 -> 24 px.
ORB_FEATURES_V3 = 16000
CLAHE_CLIP, CLAHE_TILE = 2.0, (8, 8)
RATIO_TEST_V3 = 0.7
MIN_GOOD_V3 = 30
MIN_INLIERS_V3 = 30
MIN_INLIER_RATIO_V3 = 0.35
RANSAC_PX_V3 = 4.0
MAX_RESIDUAL_PX_V3 = 4.0
MAX_CORNER_SHIFT_PX_V3 = 24.0
RANSAC_SEED_V3 = 12345
_MASK_CACHE: dict = {}


def _static_mask_1280(places: Sequence[PlaceGeo]) -> np.ndarray:
    key = tuple((p.id, p.polygon.tobytes()) for p in places)
    if key not in _MASK_CACHE:
        _MASK_CACHE.clear()
        _MASK_CACHE[key] = static_mask(_config(places, "1280"), 3)
    return _MASK_CACHE[key]


def _gray_clahe(image: np.ndarray) -> np.ndarray:
    return cv2.createCLAHE(CLAHE_CLIP, CLAHE_TILE).apply(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))


def align(reference_1280: np.ndarray, frame_1280: np.ndarray, mask_places: Sequence[PlaceGeo]) -> tuple[np.ndarray, dict]:
    """Contrôle de cadrage sur les zones statiques puis recalage de l'image dans le repère de la référence.

    Lève ImageRejetee("cadrage", ...) : correspondances insuffisantes (vue non vérifiable) ou déplacement trop
    grand (vue incompatible). Aucune image n'est analysée sur un cadrage non vérifié, sauf contournement explicite.
    """
    msg = "Cette image ne correspond pas au cadrage de la caméra de référence : "
    mask = _static_mask_1280(mask_places)
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES_V3)
    ka, da = orb.detectAndCompute(_gray_clahe(reference_1280), mask)
    kb, db = orb.detectAndCompute(_gray_clahe(frame_1280), mask)
    if da is None or db is None:
        raise ImageRejetee("cadrage", msg + "aucun point statique détecté.")
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [q[0] for q in pairs if len(q) == 2 and q[0].distance < RATIO_TEST_V3 * q[1].distance]
    if len(good) < MIN_GOOD_V3:
        raise ImageRejetee("cadrage", msg + f"cadrage non vérifiable, correspondances statiques insuffisantes "
                                            f"({len(good)} < {MIN_GOOD_V3}).", dict(correspondances=len(good)))
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    cv2.setRNGSeed(RANSAC_SEED_V3)
    matrix, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX_V3)
    if matrix is None or inl is None:
        raise ImageRejetee("cadrage", msg + "recalage impossible.")
    inside = inl.ravel().astype(bool)
    n = int(inside.sum())
    if n < MIN_INLIERS_V3 or n / len(good) < MIN_INLIER_RATIO_V3:
        raise ImageRejetee("cadrage", msg + f"cadrage non vérifiable, points statiques cohérents insuffisants "
                                            f"({n} sur {len(good)}).", dict(correspondances=len(good), inliers=n))
    err = np.linalg.norm(src @ matrix[:, :2].T + matrix[:, 2] - dst, axis=1)
    corners = np.float32([[0, 0], [WORK_W - 1, 0], [0, WORK_H - 1], [WORK_W - 1, WORK_H - 1]])
    shift = float(np.linalg.norm(corners @ matrix[:, :2].T + matrix[:, 2] - corners, axis=1).max())
    residual = float(np.median(err[inside]))
    if shift > MAX_CORNER_SHIFT_PX_V3 or residual > MAX_RESIDUAL_PX_V3:
        raise ImageRejetee("cadrage", msg + f"caméra déplacée (déplacement estimé {shift:.1f} px, "
                                            f"résidu {residual:.2f} px).", dict(deplacement_px=shift))
    aligned = cv2.warpAffine(frame_1280, matrix, (WORK_W, WORK_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
    return aligned, dict(matches=len(good), inliers=n, median_residual_px=residual, max_corner_shift_px=shift,
                         recale=True, matrix_1280=matrix.tolist(), echelle_controle="1280x720 CLAHE")


# ============================================================== 4-6. descripteurs, SVM, incertitude
@dataclass
class ModelV3:
    pipeline: Any
    info: dict
    places: list[PlaceGeo]
    reference: np.ndarray
    background: np.ndarray
    background_ratio: np.ndarray = field(init=False)
    background_grad: np.ndarray = field(init=False)

    def __post_init__(self):
        self.background_ratio = local_ratio(self.background)
        self.background_grad = gradient(self.background)


def load_model(models_dir: Path = MODELS_V3, config_path: Path = CONFIG_256) -> ModelV3:
    models_dir = Path(models_dir)
    info = json.loads((models_dir / "model_info.json").read_text(encoding="utf-8"))
    for name, key in (("svm_pipeline.joblib", "pipeline_sha256"), ("fond_vide_1280.png", "fond_vide_sha256"),
                      ("reference_1280.jpg", "reference_sha256")):
        if sha256(models_dir / name) != info[key]:
            raise ValueError(f"{name} ne correspond pas à l'empreinte enregistrée dans model_info.json.")
    if sha256(Path(config_path)) != info["configuration_sha256"]:
        raise ValueError("configs/parking_v3_256.json ne correspond pas à la configuration du modèle gelé.")
    pipe = load_pipeline(models_dir / "svm_pipeline.joblib")
    ref = D.read_bgr(models_dir / "reference_1280.jpg")
    bg = cv2.imread(str(models_dir / "fond_vide_1280.png"))
    places = load_places_v3(config_path)
    disabled = info.get("fiabilite_fonctionnelle", {}).get("places_desactivees", {})
    for p in places:                     # contrôle fonctionnel du gel : place estimée -> non fiable
        if p.id in disabled:
            p.fiabilite, p.motif = "non_fiable", disabled[p.id]
    return ModelV3(pipe, info, places, ref, bg)


def describe_places(image_1280: np.ndarray, places: Sequence[PlaceGeo], variante: dict,
                    background_ratio: np.ndarray, background_grad: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Descripteurs de la variante retenue, une ligne par place ; renvoie aussi les vignettes 96×96."""
    res, crop, mask, desc = variante["resolution"], variante["decoupage"], variante["masque"], variante["descripteur"]
    parts, crops = [], []
    if mask != "fond":
        crops = D.crop_regions(D.to_resolution(image_1280, res), _config(places, res), crop)
        parts.append(D.select_columns(D.describe(crops, "plain" if mask == "plain+fond" else mask),
                                      "hog_lbp" if desc == "hog_lbp+fond" else desc))
    if mask in ("fond", "plain+fond"):
        parts.append(D.background_features(image_1280, background_ratio, background_grad,
                                           D.polygon_masks(_config(places, "1280"))))
    if not crops:
        crops = D.crop_regions(image_1280, _config(places, "1280"), "bbox")
    return np.hstack(parts).astype(np.float32), crops


def states(scores: np.ndarray, seuil: float, marge: float) -> list[str]:
    out = []
    for s in scores:
        if abs(s - seuil) < marge:
            out.append("incertaine")
        else:
            out.append("occupee" if s > seuil else "libre")
    return out


def background_signal(image_1280: np.ndarray, places: Sequence[PlaceGeo], background_ratio: np.ndarray) -> np.ndarray:
    e = evidence(image_1280, background_ratio)
    return np.array([e[m].mean() for m in D.polygon_masks(_config(places, "1280"))], dtype=float)


# ============================================================== 7. analyse complète
@dataclass
class PlaceResult:
    id: str
    fiabilite: str
    etat: str                    # libre | occupee | incertaine | non_fiable
    score: float | None
    signal_fond: float | None
    polygon: np.ndarray
    vignette: np.ndarray | None
    motif: str = ""


@dataclass
class Analyse:
    statut: str                  # analysee | rejetee
    etape_refus: str | None
    message: str
    avertissements: list[str]
    qualite: dict
    cadrage: dict
    places: list[PlaceResult]
    temps_ms: dict
    image: np.ndarray            # image 1280×720 (recalée si acceptée)
    diagnostic: bool = False

    def compte(self, fiabilites: Sequence[str] = ("verifiee", "estimee")) -> dict:
        sel = [p for p in self.places if p.fiabilite in fiabilites]
        c = {e: sum(1 for p in sel if p.etat == e) for e in ETATS}
        decided = c["libre"] + c["occupee"]
        c["total"] = len(sel)
        c["taux_occupation"] = c["occupee"] / decided if decided else None
        return c

    def bilan(self) -> dict:
        return dict(toutes=self.compte(("verifiee", "estimee", "non_fiable")),
                    verifiees=self.compte(("verifiee",)), estimees=self.compte(("estimee",)),
                    non_fiables=sum(1 for p in self.places if p.fiabilite == "non_fiable"))


def analyse(image: np.ndarray, model: ModelV3, contourner_cadrage: bool = False) -> Analyse:
    """Analyse complète. Une image refusée renvoie statut='rejetee' et AUCUNE prédiction."""
    t = {}
    t0 = time.perf_counter()
    qualite, cadrage, warns = {}, {}, []
    try:
        img, fmt = normalize_input(image)
        if fmt["resolution_inferieure"]:
            warns.append(f"Résolution d'origine {fmt['largeur_origine']}×{fmt['hauteur_origine']} inférieure à "
                         "1280×720 : les places lointaines sont moins détaillées.")
        t["format"] = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        qualite = quality_metrics(img)
        verdict, msgs = quality_verdict(qualite, model.info.get("qualite", {}).get("seuils", {}))
        qualite["verdict"] = verdict
        t["qualite"] = (time.perf_counter() - t1) * 1000
        if verdict == "rejet":
            raise ImageRejetee("qualite", " ".join(msgs), qualite)
        warns.extend(msgs)
        t2 = time.perf_counter()
        try:   # masque ORB : les 256 places (toute zone où une voiture peut se garer est exclue)
            img, cadrage = align(model.reference, img, model.places)
            cadrage["verdict"] = "accepte"
        except ImageRejetee as exc:
            if not contourner_cadrage:
                raise
            cadrage = dict(verdict="refuse_contourne", raison=exc.message)
            warns.append("MODE DIAGNOSTIC : contrôle de cadrage contourné, résultats non garantis.")
        t["cadrage"] = (time.perf_counter() - t2) * 1000
    except ImageRejetee as exc:
        return Analyse("rejetee", exc.etape, exc.message, warns, qualite,
                       dict(cadrage, verdict="refuse") if exc.etape == "cadrage" else cadrage,
                       [], dict(t, total=(time.perf_counter() - t0) * 1000),
                       image if isinstance(image, np.ndarray) and image.ndim == 3 else np.zeros((1, 1, 3), np.uint8))
    analysed = [p for p in model.places if p.fiabilite != "non_fiable"]
    t3 = time.perf_counter()
    X, crops = describe_places(img, analysed, model.info["variante"], model.background_ratio, model.background_grad)
    t["descripteurs"] = (time.perf_counter() - t3) * 1000
    t4 = time.perf_counter()
    scores = model.pipeline.decision_function(X)
    t["svm"] = (time.perf_counter() - t4) * 1000
    t5 = time.perf_counter()
    inc = model.info["incertitude"]
    labels = states(scores, inc["seuil"], inc["marge"])
    sig = background_signal(img, analysed, model.background_ratio)
    accord = set(inc.get("accord_fond_pour", ["estimee"]))
    results = {}
    for p, s, e, crop, g in zip(analysed, scores, labels, crops, sig):
        motif = "score SVM trop proche du seuil de décision" if e == "incertaine" else ""
        if p.fiabilite in accord and e in ("libre", "occupee"):
            fond_occ = g > inc["seuil_signal_fond"]
            if fond_occ != (e == "occupee"):
                e, motif = "incertaine", "désaccord entre le SVM et le signal « fond vide »"
        results[p.id] = PlaceResult(p.id, p.fiabilite, e, float(s), float(g), p.polygon, crop, motif)
    for p in model.places:
        if p.id not in results:
            results[p.id] = PlaceResult(p.id, p.fiabilite, "non_fiable", None, None, p.polygon, None, p.motif)
    t["decision"] = (time.perf_counter() - t5) * 1000
    t["total"] = (time.perf_counter() - t0) * 1000
    return Analyse("analysee", None, "Analyse terminée.", warns, qualite, cadrage,
                   [results[p.id] for p in model.places], t, img, diagnostic=cadrage.get("verdict") == "refuse_contourne")


# ============================================================== rendu
COLORS = dict(libre=(149, 201, 54), occupee=(112, 107, 240), incertaine=(0, 220, 255), non_fiable=(160, 160, 160))


def _dashed(img, pts, color, thick=1, dash=6):
    pts = np.asarray(pts, float)
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        n = max(1, int(np.linalg.norm(b - a) / dash))
        for i in range(0, n, 2):
            p, q = a + (b - a) * i / n, a + (b - a) * min(i + 1, n) / n
            cv2.line(img, tuple(np.int32(np.rint(p))), tuple(np.int32(np.rint(q))), color, thick, cv2.LINE_AA)


def render(result: Analyse, show_ids: bool = False, alpha: float = 0.28, highlight: str | None = None,
           show_unanalysed_ids: bool = False) -> np.ndarray:
    """Image annotée : plein = place vérifiée, pointillés = place estimée, gris = non fiable (non classée)."""
    img = result.image.copy()
    if result.statut != "analysee":
        return img
    fill = img.copy()
    for p in result.places:
        if p.etat != "non_fiable":
            cv2.fillPoly(fill, [np.int32(np.rint(p.polygon))], COLORS[p.etat])
    img = cv2.addWeighted(fill, alpha, img, 1 - alpha, 0)
    for p in result.places:
        col = COLORS[p.etat]
        if p.fiabilite == "verifiee":
            cv2.polylines(img, [np.int32(np.rint(p.polygon))], True, col, 2, cv2.LINE_AA)
        elif p.fiabilite == "estimee":
            _dashed(img, p.polygon, col, 2)
        else:
            _dashed(img, p.polygon, col, 1, dash=4)
        if p.id == highlight:
            cv2.polylines(img, [np.int32(np.rint(p.polygon))], True, (255, 255, 255), 3, cv2.LINE_AA)
        if show_ids and (p.etat != "non_fiable" or show_unanalysed_ids):
            c = p.polygon.mean(0)
            cv2.putText(img, p.id[1:], (int(c[0]) - 9, int(c[1]) + 4), cv2.FONT_HERSHEY_PLAIN, 0.8, (255, 255, 255), 1,
                        cv2.LINE_AA)
    if result.diagnostic:
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (60, 60, 230), 6)
    return img


def place_at(result: Analyse, x: float, y: float) -> PlaceResult | None:
    hits = [p for p in result.places if cv2.pointPolygonTest(np.float32(p.polygon), (float(x), float(y)), False) >= 0]
    if not hits:
        return None
    return min(hits, key=lambda p: np.linalg.norm(p.polygon.mean(0) - [x, y]))


def report(result: Analyse, source: str | None = None) -> dict:
    return dict(source=source, statut=result.statut, etape_refus=result.etape_refus, message=result.message,
                avertissements=result.avertissements, qualite=result.qualite,
                cadrage={k: v for k, v in result.cadrage.items() if k not in ("matrix", "matrix_1280")},
                bilan=result.bilan() if result.statut == "analysee" else None,
                temps_ms={k: round(v, 1) for k, v in result.temps_ms.items()}, diagnostic=result.diagnostic,
                places=[dict(id=p.id, fiabilite=p.fiabilite, etat=p.etat,
                             score=None if p.score is None else round(p.score, 4),
                             signal_fond=None if p.signal_fond is None else round(p.signal_fond, 4), motif=p.motif)
                        for p in result.places])
