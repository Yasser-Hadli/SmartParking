"""Jeu de données V3 (P001–P100) : vignettes découpées dans les images PKLot ORIGINALES + états XML officiels.

Périmètre (décision du 2026-12-26) : seules les 100 places P001–P100 sont utilisées, parce que leur
géométrie et leurs états viennent des XML officiels PKLot. Les places candidates P101+ ne sont pas
validées et ne sont lues nulle part ici.

Règles :
  - seules les images des sélections Train / Validation (annotations/v3/selection_*.csv) sont lues ;
    toute date Test est refusée (dates lues dans le NOM du fichier, avant toute ouverture) ;
  - un état XML absent n'est jamais converti en 0 : la place est simplement exclue ;
  - la géométrie est celle des XML (identique dans tous les fichiers), en pixels 1280×720 ;
    pour la résolution 640×640, image ET polygones sont mis à l'échelle (x × 0,5 ; y × 0,8889).

Variantes de vignettes (toutes 96×96 BGR uint8, contrat de features.py inchangé) :
  - crop « bbox »     : rectangle englobant du polygone, redimensionné (exactement localization.extract_spots) ;
  - crop « redresse » : polygone redressé en perspective (même calcul que pipeline_v2.extract_spots_v2).
Descripteurs : « plain » = features.extract_features(mode='hog_lbp') ; « ellipse » = pipeline_v2.extract_features_v2.
HOG seul et LBP seul sont des colonnes de « plain » (4356 premières / 10 dernières), vérifié par les tests.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from smartparking import features as F
from smartparking.localization import Configuration, extract_spots, parse_config
from smartparking.pipeline_v2 import CROP_DST, extract_features_v2, order_corners
from smartparking.pklot_raw import SCALE_X, SCALE_Y, load_allowed_dates, parse_stem, parse_xml

ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = ROOT / "annotations" / "v3"
CORRESPONDANCE = ANNOTATIONS / "correspondance_p001_p100_xml.csv"
SELECTIONS = {"train": ANNOTATIONS / "selection_train.csv", "valid": ANNOTATIONS / "selection_valid.csv"}
RESOLUTIONS: dict[str, tuple[int, int]] = {"1280": (1280, 720), "640": (640, 640)}
CROPS = ("bbox", "redresse")
MASKS = ("plain", "ellipse")
HOG_DIM = 4356
LBP_DIM = 10
FEATURE_DIM = HOG_DIM + LBP_DIM
ROWS = (("R1", 1, 22), ("R2", 23, 44), ("R3", 45, 66), ("R4", 67, 88), ("R5", 89, 100))  # de haut en bas


def row_of(place_id: str) -> str:
    n = int(place_id[1:])
    for name, a, b in ROWS:
        if a <= n <= b:
            return name
    raise ValueError(f"Place hors P001–P100 : {place_id}")


# --------------------------------------------------------------------------- géométrie
@dataclass(frozen=True)
class Place:
    place_id: str
    xml_id: int
    polygon_1280: tuple[tuple[int, int], ...]


def load_places(path: Path = CORRESPONDANCE) -> list[Place]:
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            pts = tuple(tuple(int(v) for v in p.split()) for p in r["xml_points_1280"].split(";"))
            if len(pts) != 4:
                raise ValueError(f"{r['place_id']} : 4 sommets attendus")
            out.append(Place(r["place_id"], int(r["xml_id"]), pts))
    ids = [p.place_id for p in out]
    if ids != [f"P{i:03d}" for i in range(1, 101)]:
        raise ValueError("La correspondance doit contenir exactement P001–P100, dans l'ordre.")
    if len({p.xml_id for p in out}) != 100:
        raise ValueError("Identifiant XML affecté deux fois.")
    return out


def scale_polygon(points, resolution: str) -> list[list[int]]:
    w, h = RESOLUTIONS[resolution]
    a = np.asarray(points, dtype=float)
    if resolution == "640":
        a = a * [SCALE_X, SCALE_Y]
    a = np.rint(a).astype(int)
    a[:, 0] = np.clip(a[:, 0], 0, w - 1)
    a[:, 1] = np.clip(a[:, 1], 0, h - 1)
    return a.tolist()


def config_dict(resolution: str, reference_image: str, places: Sequence[Place] | None = None) -> dict:
    places = places if places is not None else load_places()
    w, h = RESOLUTIONS[resolution]
    return {
        "reference": {"camera_id": "pklot_pucpr", "image": reference_image, "width": w, "height": h},
        "description": ("Configuration V3 : les 100 places P001–P100, polygones des XML officiels PKLot "
                        f"(identiques dans tous les fichiers), résolution {w}×{h}. Les places P101+ "
                        "ne sont pas validées et ne figurent pas ici."),
        "regions": [{"id": p.place_id, "type": "polygon", "points": scale_polygon(p.polygon_1280, resolution)}
                    for p in places],
    }


def make_config(resolution: str, reference_image: str = "-") -> Configuration:
    return parse_config(config_dict(resolution, reference_image))


# --------------------------------------------------------------------------- images
def to_resolution(image: np.ndarray, resolution: str) -> np.ndarray:
    """Image quelconque -> résolution de travail (étirement, comme l'export Roboflow 640×640)."""
    w, h = RESOLUTIONS[resolution]
    if image.shape[1] == w and image.shape[0] == h:
        return image
    shrink = image.shape[1] > w or image.shape[0] > h
    return cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)


def read_bgr(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Image illisible : {path}")
    return img


def crop_regions(image: np.ndarray, config: Configuration, crop: str) -> list[np.ndarray]:
    """Vignettes 96×96 dans l'ordre de config.regions."""
    if crop == "bbox":
        return [s.image for s in extract_spots(image, config)]
    if crop == "redresse":
        if image.shape[:2] != (config.height, config.width):
            raise ValueError("Dimensions incompatibles avec la configuration")
        out = []
        for r in config.regions:
            M = cv2.getPerspectiveTransform(order_corners(r.polygon), CROP_DST)
            out.append(cv2.warpPerspective(image, M, (96, 96), flags=cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_REPLICATE))
        return out
    raise ValueError(f"Découpage inconnu : {crop}")


def describe(crops: Sequence[np.ndarray], mask: str) -> np.ndarray:
    if mask == "plain":
        return F.extract_features(crops, mode="hog_lbp")
    if mask == "ellipse":
        return extract_features_v2(crops)
    raise ValueError(f"Masque inconnu : {mask}")


def select_columns(X: np.ndarray, descriptor: str) -> np.ndarray:
    if descriptor == "hog_lbp":
        return X
    if descriptor == "hog":
        return X[:, :HOG_DIM]
    if descriptor == "lbp":
        return X[:, HOG_DIM:]
    raise ValueError(f"Descripteur inconnu : {descriptor}")


# --------------------------------------------------------------------------- sélections
def load_selection(split: str, manifest: Path | None = None) -> list[dict]:
    if split not in SELECTIONS:
        raise ValueError("Seuls les splits train et valid sont autorisés.")
    allowed, _ = load_allowed_dates(manifest) if manifest else load_allowed_dates()
    with open(SELECTIONS[split], encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        date, _, _ = parse_stem(r["image"])
        if allowed.get(date) != split:
            raise ValueError(f"{r['image']} : date hors du split {split}")
    return rows


def index_files(root: Path, suffix: str, allowed: dict[str, str]) -> dict[str, Path]:
    """stem -> chemin, sur les seuls NOMS de fichiers ; les dates hors Train/Validation sont ignorées
    (jamais ouvertes)."""
    out: dict[str, Path] = {}
    for p in Path(root).rglob(f"*{suffix}"):
        try:
            date, _, _ = parse_stem(p.stem)
        except ValueError:
            continue
        if date in allowed:
            out.setdefault(p.stem, p)
    return out


def xml_labels(xml_path: Path, places: Sequence[Place]) -> list[int | None]:
    states = {s.xml_id: s.occupied for s in parse_xml(xml_path)}
    return [states.get(p.xml_id) for p in places]


@dataclass
class SplitData:
    X: np.ndarray            # (N, 4366) float32
    y: np.ndarray            # (N,) int8
    image: np.ndarray        # (N,) str
    date: np.ndarray         # (N,) str
    place: np.ndarray        # (N,) str
    meteo: np.ndarray        # (N,) str
    heure: np.ndarray        # (N,) int


def build_split(split: str, images_root: Path, xml_root: Path, resolution: str, crop: str, mask: str,
                degrade=None, background: np.ndarray | None = None) -> SplitData:
    """Vignettes et descripteurs d'un split. ``degrade`` : fonction image_1280 -> image (essais de robustesse)."""
    allowed, _ = load_allowed_dates()
    rows = load_selection(split)
    places = load_places()
    config = make_config(resolution)
    imgs = index_files(images_root, ".jpg", allowed)
    xmls = index_files(xml_root, ".xml", allowed)
    Xs, ys, meta = [], [], []
    if background is not None:          # descripteurs « fond » : toujours en 1280×720, polygones XML
        from smartparking.geometrie_v3 import gradient, local_ratio
        bratio, bgrad, bmasks = local_ratio(background), gradient(background), polygon_masks(make_config("1280"))
    for r in rows:
        stem = r["image"]
        if stem not in imgs or stem not in xmls:
            raise FileNotFoundError(f"Image ou XML manquant pour {stem}")
        labels = xml_labels(xmls[stem], places)
        image = read_bgr(imgs[stem])
        if image.shape[:2] != (720, 1280):
            raise ValueError(f"{stem} : 1280×720 attendu, {image.shape[1]}×{image.shape[0]} lu")
        if degrade is not None:
            image = degrade(image)
        keep = [i for i, v in enumerate(labels) if v is not None]   # état absent : exclu, jamais 0
        if not keep:
            continue
        if background is not None:
            Xs.append(background_features(image, bratio, bgrad, [bmasks[i] for i in keep]))
        else:
            crops = crop_regions(to_resolution(image, resolution), config, crop)
            Xs.append(describe([crops[i] for i in keep], mask))
        ys.extend(int(labels[i]) for i in keep)
        meta.extend((stem, r["date"], places[i].place_id, r["meteo"], int(r["heure"])) for i in keep)
    m = np.array(meta, dtype=object)
    return SplitData(np.vstack(Xs).astype(np.float32), np.asarray(ys, dtype=np.int8),
                     m[:, 0].astype(str), m[:, 1].astype(str), m[:, 2].astype(str), m[:, 3].astype(str),
                     m[:, 4].astype(int))


BACKGROUND_FEATURES = ("moyenne", "ecart_type", "q50", "q75", "q90", "part_sup_0_15", "part_sup_0_30", "gradient_plus")


def background_features(image_1280: np.ndarray, background_ratio: np.ndarray, background_grad: np.ndarray,
                        masks: Sequence[np.ndarray]) -> np.ndarray:
    """8 statistiques par place de l'écart au parking vide (geometrie_v3.evidence), (n_places, 8) float32."""
    from smartparking.geometrie_v3 import evidence, gradient
    e = evidence(image_1280, background_ratio)
    gp = np.maximum(gradient(image_1280) - background_grad, 0)
    out = np.empty((len(masks), len(BACKGROUND_FEATURES)), np.float32)
    for k, m in enumerate(masks):
        v = e[m]
        out[k] = (v.mean(), v.std(), *np.quantile(v, [0.5, 0.75, 0.9]), (v > 0.15).mean(), (v > 0.30).mean(),
                  gp[m].mean())
    return out


def polygon_masks(config: Configuration) -> list[np.ndarray]:
    out = []
    for r in config.regions:
        m = np.zeros((config.height, config.width), np.uint8)
        cv2.fillPoly(m, [np.int32(r.polygon)], 1)
        out.append(m.astype(bool))
    return out


def cache_key(split: str, resolution: str, crop: str, mask: str) -> str:
    sel = hashlib.sha256(SELECTIONS[split].read_bytes()).hexdigest()[:12]
    return f"{split}_{resolution}_{crop}_{mask}_{sel}"


def load_or_build(split: str, images_root: Path, xml_root: Path, cache_dir: Path,
                  resolution: str, crop: str, mask: str, background: np.ndarray | None = None) -> SplitData:
    """mask='fond' : descripteurs de différence au parking vide (background requis)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = cache_key(split, resolution, crop, mask)
    if background is not None:
        key += "_" + hashlib.sha256(background.tobytes()).hexdigest()[:12]
    path = cache_dir / f"{key}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return SplitData(z["X"], z["y"], z["image"], z["date"], z["place"], z["meteo"], z["heure"])
    d = build_split(split, images_root, xml_root, resolution, crop, mask, background=background)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, X=d.X, y=d.y, image=d.image, date=d.date, place=d.place, meteo=d.meteo, heure=d.heure)
    tmp.replace(path)
    return d


def write_config(path: Path, resolution: str, reference_image: str) -> None:
    data = config_dict(resolution, reference_image)
    parse_config(data)
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    path = Path(path)
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise FileExistsError(f"{path} existe avec un autre contenu : jamais écrasé.")
    path.write_text(text, encoding="utf-8")
