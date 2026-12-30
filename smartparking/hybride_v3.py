"""Contrôle auxiliaire expérimental : YOLOX-Nano CPU et SVM V3 inchangé.

Les détections sont des indices, jamais des places supplémentaires. Un conflit
avec un SVM libre entraîne une abstention, pas une occupation forcée.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from smartparking import pipeline_v3 as P

WEIGHTS = P.ROOT / "models" / "auxiliaire" / "yolox_nano.onnx"
SHA256 = "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"
CONFIG = P.ROOT / "configs" / "parking_v3_hybride_experimental.json"


def load_model() -> P.ModelV3:
    """Charge d'abord le gel V3 ; aucune géométrie non validée n'est activée."""
    model = P.load_model()
    experimental = P.load_places_v3(CONFIG)
    if len(experimental) != len(model.places):
        raise ValueError("La configuration expérimentale ne contient pas les mêmes régions que V3.")
    for a, b in zip(experimental, model.places):
        if a.id != b.id or a.fiabilite != b.fiabilite or not np.array_equal(a.polygon, b.polygon):
            raise ValueError("Configuration expérimentale différente du gel : validation indépendante requise.")
    model.places = experimental
    return model


@dataclass
class Vehicle:
    box: tuple[float, float, float, float]
    score: float
    classe: int
    place: str | None = None
    statut: str = "sans_association"


class Detector:
    def __init__(self, path: Path = WEIGHTS):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Poids du détecteur absents : {path}")
        if P.sha256(path) != SHA256:
            raise ValueError("Empreinte des poids YOLOX-Nano incorrecte.")
        self.net = cv2.dnn.readNetFromONNX(str(path))

    def detect(self, image: np.ndarray, threshold: float = 0.3) -> list[Vehicle]:
        h, w = image.shape[:2]
        # Vue complète et fenêtres chevauchantes : aucun recadrage de l'affichage.
        windows = [(0, 0, w, h)]
        tw, th = min(416, w), min(320, h)
        xs = sorted(set(list(range(0, max(1, w-tw+1), max(1, tw//2))) + [max(0, w-tw)]))
        ys = sorted(set(list(range(0, max(1, h-th+1), max(1, th//2))) + [max(0, h-th)]))
        windows += [(x, y, x+tw, y+th) for y in ys for x in xs]
        grids, strides = [], []
        for stride in (8, 16, 32):
            yy, xx = np.meshgrid(np.arange(416 // stride), np.arange(416 // stride), indexing="ij")
            grids.append(np.stack((xx, yy), axis=-1).reshape(-1, 2))
            strides.append(np.full((xx.size, 1), stride))
        grid, stride = np.concatenate(grids), np.concatenate(strides)
        boxes, scores, classes = [], [], []
        for x0, y0, x1, y1 in windows:
            crop = image[y0:y1, x0:x1]
            ratio = min(416 / crop.shape[0], 416 / crop.shape[1])
            resized = cv2.resize(crop, (int(crop.shape[1]*ratio), int(crop.shape[0]*ratio)))
            canvas = np.full((416, 416, 3), 114, dtype=np.uint8)
            canvas[:resized.shape[0], :resized.shape[1]] = resized
            self.net.setInput(np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32))
            pred = self.net.forward()[0].copy()
            pred[:, :2] = (pred[:, :2] + grid) * stride
            pred[:, 2:4] = np.exp(np.clip(pred[:, 2:4], -20, 20)) * stride
            cls = pred[:, 5:].argmax(axis=1)
            conf = pred[:, 4] * pred[np.arange(len(pred)), 5 + cls]
            for p, c, s in zip(pred, cls, conf):
                if c not in (2, 3, 5, 7) or s < threshold:
                    continue
                cx, cy, bw, bh = p[:4] / ratio
                # Une boîte tronquée par une tuile interne est récupérée depuis une tuile voisine.
                # Les bords de l'image complète restent autorisés.
                if ((x0 > 0 and cx-bw/2 < 2) or (y0 > 0 and cy-bh/2 < 2)
                        or (x1 < w and cx+bw/2 > crop.shape[1]-2)
                        or (y1 < h and cy+bh/2 > crop.shape[0]-2)):
                    continue
                a, b = max(x0, x0 + cx - bw/2), max(y0, y0 + cy - bh/2)
                c2, d = min(x1, x0 + cx + bw/2), min(y1, y0 + cy + bh/2)
                if c2 > a and d > b:
                    boxes.append([float(a), float(b), float(c2-a), float(d-b)])
                    scores.append(float(s)); classes.append(int(c))
        if not boxes:
            return []
        keep = np.asarray(cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.4)).reshape(-1)
        return [Vehicle((boxes[i][0], boxes[i][1], boxes[i][0]+boxes[i][2], boxes[i][1]+boxes[i][3]),
                        scores[i], classes[i]) for i in keep]


def associate(vehicles: list[Vehicle], places: list[P.PlaceResult]) -> None:
    """Association prudente par inclusion du centre et surface du véhicule couverte."""
    for v in vehicles:
        x1, y1, x2, y2 = v.box
        area = (x2-x1)*(y2-y1)
        if area <= 0:
            continue
        rect = np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]], np.float32)
        centre = ((x1+x2)/2, (y1+y2)/2)
        candidates = []
        for p in places:
            poly = np.asarray(p.polygon, np.float32)
            if cv2.pointPolygonTest(poly, centre, False) < 0:
                continue
            intersection, _ = cv2.intersectConvexConvex(cv2.convexHull(poly), rect)
            fraction = float(intersection) / area
            if fraction >= 0.5:
                candidates.append((fraction, p))
        candidates.sort(key=lambda t: t[0], reverse=True)
        if len(candidates) > 1 and candidates[1][0] >= 0.8*candidates[0][0]:
            v.statut = "association_ambiguë"
        elif candidates:
            v.place = candidates[0][1].id
            v.statut = "region_non_analysee" if candidates[0][1].etat == "non_fiable" else "associé"


def analyse(image: np.ndarray, model: P.ModelV3, detector: Detector,
            contourner_cadrage: bool = False) -> P.Analyse:
    result = P.analyse(image, model, contourner_cadrage=contourner_cadrage)
    if result.statut != "analysee":
        return result
    start = time.perf_counter()
    vehicles = detector.detect(result.image)
    associate(vehicles, result.places)
    result.places = copy.deepcopy(result.places)
    by_id = {p.id: p for p in result.places}
    for v in vehicles:
        if v.place and by_id[v.place].etat == "libre":
            p = by_id[v.place]
            p.etat = "incertaine"
            p.motif = "SVM libre ; véhicule détecté dans la région : association à vérifier"
    result.vehicles = vehicles
    result.temps_ms["detecteur"] = (time.perf_counter()-start)*1000
    result.temps_ms["total"] += result.temps_ms["detecteur"]
    return result


def render(result: P.Analyse, show_ids: bool = False, highlight: str | None = None,
           show_vehicles: bool = True) -> np.ndarray:
    img = P.render(result, show_ids=show_ids, highlight=highlight)
    if show_vehicles:
        for v in getattr(result, "vehicles", []):
            if v.statut != "associé":
                x1,y1,x2,y2 = map(int, v.box)
                cv2.rectangle(img, (x1,y1), (x2,y2), (255,0,255), 2)
    return img
