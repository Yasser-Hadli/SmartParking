"""Préparation V3 : lecture des images originales et des XML PKLot (caméra PUCPR).

Ce module ne fait AUCUN apprentissage. Il construit, de façon déterministe :
- la correspondance P001–P100 (configs/parking_auto.json) <-> identifiants XML ;
- la table des images Train/Validation (états XML, météo, heure) ;
- les sélections Train et Validation et le pilote d'annotation ;
- la géométrie candidate P101+ en coordonnées 1280×720 ;
- le tirage du contrôle aveugle.

Règles de sécurité :
- seules les dates Train/Validation du manifeste V1 sont acceptées (liste blanche) ;
  un XML d'une autre date (donc du Test) fait échouer la construction ;
- les lignes « test » du manifeste sont ignorées avant toute lecture de leurs champs ;
- un état XML absent reste « None » : il n'est jamais converti en 0 (libre) ;
- aucun fichier V1/V2 n'est écrit ; seules les sorties de annotations/v3/ le sont.

Usage :
    python -m smartparking.pklot_raw construire --pklot-root <dossier PKLot local>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "experiment_v1" / "manifest.csv"
DEFAULT_V1_CONFIG = ROOT / "configs" / "parking_auto.json"
DEFAULT_CANDIDATES_SOURCE = ROOT / "configs" / "parking_complet.json"
DEFAULT_OUTPUT = ROOT / "annotations" / "v3"

ORIG_W, ORIG_H = 1280, 720
ROBOFLOW = 640
SCALE_X, SCALE_Y = ROBOFLOW / ORIG_W, ROBOFLOW / ORIG_H  # 0.5 et 0.8889 (mesurés sur 6 images)

# Étape 2bis (validée) : la cible 18 h 30 surreprésentait le soir (12 % contre 3 % disponibles,
# distance 0,13). Nouvelles cibles + ajouts ciblés « rare_R5 » pour les places pavées rares.
TRAIN_TARGETS_H_V0 = (6.5, 8, 10, 12, 14, 16, 18.5)       # sélection initiale (archivée)
TRAIN_TARGETS_H = (6.5, 8, 9.5, 11, 12.5, 14, 15.5, 17)
VALID_TARGETS_H = (6.5, 8, 10, 12, 14, 16, 17.5, 18.5)
RARE_PLACES = ("P096", "P099")   # rangée pavée : occupées surtout le soir (4,0 % et 2,3 % des images Train)
RARE_MIN_OCCUPIED = 10           # objectif d'exemples occupés par place rare (Train seulement)
MIN_SPACING_MIN = 60
MAX_TARGET_DISTANCE_MIN = 90
TRAIN_MAX_MISSING = 4      # images partielles admises en Train (places sans état exclues)
VALID_MAX_MISSING = 0      # Validation : images complètes seulement
INTERMEDIATE = (11.0, 40.0)
INTERMEDIATE_CENTER = 25.0
SEED_CONTROLE = 20261228
N_CONTROLE = 10

# Pilote pré-enregistré (10 images Validation). Voir annotations/v3/README.md.
REPLACED_PILOT_IMAGE = "2012-10-17_06_29_32"
PILOT = (
    ("2012-11-10_06_32_38", "aube", "faible", ""),
    ("2012-10-17_07_29_34", "matin", "intermediaire",
     "remplace 2012-10-17_06_29_32 : strate aube/forte vide dans les donnees"),
    ("2012-10-28_08_01_49", "matin", "faible", ""),
    ("2012-11-08_08_00_29", "matin", "forte", ""),
    ("2012-10-15_12_00_56", "midi", "faible", ""),
    ("2012-10-26_13_59_48", "midi", "forte", ""),
    ("2012-10-15_17_31_09", "apres-midi", "faible", ""),
    ("2012-09-20_15_59_39", "apres-midi", "forte", ""),
    ("2012-10-28_18_32_19", "soir", "faible", ""),
    ("2012-10-26_18_35_01", "soir", "forte", ""),
)

_STEM = re.compile(r"^(\d{4}-\d\d-\d\d)_(\d\d)_(\d\d)_(\d\d)$")


# --------------------------------------------------------------------------- lecture XML
@dataclass(frozen=True)
class Space:
    xml_id: int
    occupied: Optional[int]          # 0, 1, ou None si l'attribut est absent
    contour: tuple                   # 4 sommets (x, y) en pixels 1280×720


def parse_stem(stem: str) -> tuple[str, int, int]:
    m = _STEM.match(stem)
    if not m:
        raise ValueError(f"Nom d'image inattendu : {stem}")
    return m.group(1), int(m.group(2)), int(m.group(3))


def parse_xml(path: Path) -> list[Space]:
    root = ET.parse(path).getroot()
    if root.tag != "parking":
        raise ValueError(f"{path.name} : racine <parking> attendue")
    spaces = []
    for s in root.findall("space"):
        raw = s.get("occupied")
        if raw is None:
            occ = None
        elif raw in ("0", "1"):
            occ = int(raw)
        else:
            raise ValueError(f"{path.name} : état inattendu {raw!r}")
        pts = tuple((int(p.get("x")), int(p.get("y"))) for p in s.find("contour").findall("point"))
        if len(pts) != 4:
            raise ValueError(f"{path.name} : contour à {len(pts)} points")
        spaces.append(Space(int(s.get("id")), occ, pts))
    ids = [sp.xml_id for sp in spaces]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path.name} : identifiants de place dupliqués")
    return spaces


def to_640(points: Iterable[Sequence[float]]) -> np.ndarray:
    """Coordonnées 1280×720 -> 640×640 (image Roboflow étirée)."""
    return np.asarray(points, dtype=float) * [SCALE_X, SCALE_Y]


def to_1280(points: Iterable[Sequence[float]]) -> np.ndarray:
    """Coordonnées 640×640 -> 1280×720 (inverse de to_640)."""
    return np.asarray(points, dtype=float) / [SCALE_X, SCALE_Y]


# --------------------------------------------------------------------------- manifeste
def load_allowed_dates(manifest: Path = DEFAULT_MANIFEST) -> tuple[dict[str, str], set[str]]:
    """(date -> split) pour Train/Validation, et noms d'images sources du manifeste.

    Les lignes « test » sont écartées avant toute lecture de leurs autres champs."""
    dates: dict[str, str] = {}
    sources: set[str] = set()
    with open(manifest, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            split = row["split"]
            if split == "test":
                continue
            if split not in ("train", "valid"):
                raise ValueError(f"Split inattendu dans le manifeste : {split}")
            d = row["capture_date"]
            if dates.setdefault(d, split) != split:
                raise ValueError(f"Date {d} présente dans deux splits")
            sources.add(row["source_filename"].split("_jpg.rf.")[0])
    return dates, sources


def index_xml(xml_root: Path, allowed: dict[str, str]) -> dict[str, Path]:
    """stem -> chemin XML. Refuse tout XML dont la date (lue dans le NOM) n'est pas autorisée."""
    out: dict[str, Path] = {}
    for p in sorted(Path(xml_root).rglob("*.xml")):
        date, _, _ = parse_stem(p.stem)
        if date not in allowed:
            raise ValueError(f"XML hors Train/Validation refusé : {p.name}")
        if p.stem in out:
            raise ValueError(f"XML dupliqué : {p.stem}")
        out[p.stem] = p
    if not out:
        raise ValueError(f"Aucun XML trouvé sous {xml_root}")
    return out


# --------------------------------------------------------------------------- correspondance
def _bbox(points) -> tuple[float, float, float, float]:
    a = np.asarray(points, dtype=float)
    return a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def v1_boxes(config_path: Path = DEFAULT_V1_CONFIG) -> dict[str, tuple]:
    """Rectangles V1 (x1, y1, x2, y2) en 640×640, lus sans modifier le fichier."""
    data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    out = {}
    for r in data["regions"]:
        if r.get("type") != "rectangle":
            raise ValueError(f"{r.get('id')} : rectangle attendu dans la configuration V1")
        out[r["id"]] = (r["x"], r["y"], r["x"] + r["width"], r["y"] + r["height"])
    return out


def build_mapping(boxes: dict[str, tuple], spaces: Sequence[Space],
                  min_iou: float = 0.5, max_second: float = 0.3) -> list[dict]:
    """Affectation une à une (algorithme hongrois) places V1 <-> places XML."""
    from scipy.optimize import linear_sum_assignment

    pids = sorted(boxes)
    xs = sorted(spaces, key=lambda s: s.xml_id)
    xb = [_bbox(to_640(s.contour)) for s in xs]
    m = np.array([[_iou(boxes[p], b) for b in xb] for p in pids])
    rows, cols = linear_sum_assignment(-m)
    out = []
    for i, j in zip(rows, cols):
        second = float(np.sort(m[i])[-2]) if m.shape[1] > 1 else 0.0
        if m[i, j] < min_iou or second >= max_second:
            raise ValueError(f"Correspondance ambiguë ou faible pour {pids[i]} "
                             f"(IoU {m[i, j]:.3f}, second {second:.3f})")
        a, b = boxes[pids[i]], xb[j]
        out.append(dict(place_id=pids[i], xml_id=xs[j].xml_id, iou_bbox_640=round(float(m[i, j]), 4),
                        second_iou=round(second, 4),
                        dx_centre_640=round((a[0] + a[2]) / 2 - (b[0] + b[2]) / 2, 2),
                        dy_centre_640=round((a[1] + a[3]) / 2 - (b[1] + b[3]) / 2, 2),
                        xml_points_1280=";".join(f"{x} {y}" for x, y in xs[j].contour)))
    if len({r["xml_id"] for r in out}) != len(out):
        raise ValueError("Identifiant XML affecté deux fois")
    return out


def check_fixed_geometry(xml_paths: Iterable[Path]) -> list[Space]:
    """Vérifie que chaque place a le même polygone dans tous les XML ; renvoie la géométrie."""
    ref = None
    for p in xml_paths:
        geo = {s.xml_id: s.contour for s in parse_xml(p)}
        if ref is None:
            ref = geo
        elif geo != ref:
            raise ValueError(f"Géométrie différente dans {p.name}")
    if ref is None:
        raise ValueError("Aucun XML")
    return [Space(i, None, c) for i, c in sorted(ref.items())]


# --------------------------------------------------------------------------- table des images
def build_image_table(xml_index: dict[str, Path], allowed: dict[str, str], sources: set[str]) -> list[dict]:
    rows = []
    for stem, path in sorted(xml_index.items()):
        date, h, mi = parse_stem(stem)
        spaces = parse_xml(path)
        states = [s.occupied for s in spaces]
        labelled = sum(v is not None for v in states)
        occ = states.count(1)
        rows.append(dict(image=stem, date=date, heure=h, minute=mi, split=allowed[date],
                         meteo=path.parts[-3], n_places=len(spaces), sans_etat=states.count(None),
                         libres=states.count(0), occupees=occ,
                         taux_occupation=round(100 * occ / labelled, 2) if labelled else "",
                         dans_manifeste=int(stem in sources)))
    return rows


# --------------------------------------------------------------------------- sélections
def _minutes(r: dict) -> int:
    return int(r["heure"]) * 60 + int(r["minute"])


def _rate(r: dict) -> Optional[float]:
    v = r["taux_occupation"]
    return None if v == "" else float(v)


def select_split(table: Sequence[dict], split: str, targets_h: Sequence[float], max_missing: int) -> list[dict]:
    """Sélection déterministe : par date, une image par heure cible, espacement >= 60 min,
    à 90 min au plus de la cible ; puis une image d'occupation intermédiaire par date si absente."""
    pool = [r for r in table if r["split"] == split and int(r["sans_etat"]) <= max_missing]
    out = []
    for date in sorted({r["date"] for r in pool}):
        day = sorted((r for r in pool if r["date"] == date), key=lambda r: (_minutes(r), r["image"]))
        chosen: list[tuple[dict, str]] = []

        def free(r):
            return all(abs(_minutes(r) - _minutes(c)) >= MIN_SPACING_MIN for c, _ in chosen)

        for tg in targets_h:
            cand = [r for r in day if free(r)]
            if not cand:
                continue
            best = min(cand, key=lambda r: (abs(_minutes(r) - tg * 60), int(r["sans_etat"]), _minutes(r)))
            if abs(_minutes(best) - tg * 60) <= MAX_TARGET_DISTANCE_MIN:
                chosen.append((best, f"cible_{int(tg):02d}h{int(round((tg % 1) * 60)):02d}"))
        lo, hi = INTERMEDIATE
        if not any(_rate(c) is not None and lo <= _rate(c) <= hi for c, _ in chosen):
            cand = [r for r in day if free(r) and _rate(r) is not None and lo <= _rate(r) <= hi]
            if cand:
                best = min(cand, key=lambda r: (abs(_rate(r) - INTERMEDIATE_CENTER), _minutes(r)))
                chosen.append((best, "intermediaire"))
        for r, origin in sorted(chosen, key=lambda x: _minutes(x[0])):
            out.append({**r, "origine": origin})
    return out


def check_pilot(table: Sequence[dict]) -> None:
    """Vérifie les conditions qui justifient le pilote pré-enregistré."""
    by = {r["image"]: r for r in table}
    for stem, *_ in PILOT:
        r = by.get(stem)
        if r is None or r["split"] != "valid" or int(r["sans_etat"]) != 0:
            raise ValueError(f"Image pilote invalide (absente, hors Validation ou incomplète) : {stem}")
    valid = [r for r in table if r["split"] == "valid" and int(r["sans_etat"]) == 0]
    if any(int(r["heure"]) <= 6 and _rate(r) > 40 for r in valid):
        raise ValueError("Une image d'aube à forte occupation existe : le remplacement n'est plus justifié")
    lo, hi = INTERMEDIATE
    cand = [r for r in valid if r["date"] == "2012-10-17" and lo <= _rate(r) <= hi]
    best = min(cand, key=lambda r: (abs(_rate(r) - INTERMEDIATE_CENTER), _minutes(r)))["image"]
    if best != PILOT[1][0]:
        raise ValueError(f"La règle de remplacement désigne {best}, pas {PILOT[1][0]}")


def pilot_rows(table: Sequence[dict]) -> list[dict]:
    by = {r["image"]: r for r in table}
    return [{**by[s], "strate_heure": h, "strate_occupation": o, "remarque": rem} for s, h, o, rem in PILOT]


def add_pilot_to_validation(selection: list[dict], table: Sequence[dict]) -> list[dict]:
    """Garantit pilote ⊂ sélection Validation (origine « pilote » si ajoutée)."""
    have = {r["image"] for r in selection}
    by = {r["image"]: r for r in table}
    extra = [{**by[s], "origine": "pilote"} for s, *_ in PILOT if s not in have]
    return sorted(selection + extra, key=lambda r: (r["date"], _minutes(r)))


def drop_too_close_to_pilot(selection: Sequence[dict]) -> tuple[list[dict], list[dict]]:
    """Retire les images NON pilote à moins de MIN_SPACING_MIN d'une image pilote ajoutée hors règle.

    Correction 4 (étape 2bis) : seule 2012-10-17_07_59_36 est concernée (30 min de l'image pilote
    2012-10-17_07_29_34). Les images pilote ne sont jamais retirées."""
    pilots = [r for r in selection if r["origine"] == "pilote"]
    kept, dropped = [], []
    for r in selection:
        close = r["origine"] != "pilote" and any(
            p["date"] == r["date"] and abs(_minutes(p) - _minutes(r)) < MIN_SPACING_MIN for p in pilots)
        (dropped if close else kept).append(r)
    return kept, dropped


def place_states(images: Iterable[str], xml_index: dict[str, Path], mapping: Sequence[dict]) -> dict:
    """image -> {P### : 0, 1 ou None} (lecture des XML Train/Validation uniquement)."""
    x2p = {int(r["xml_id"]): r["place_id"] for r in mapping}
    return {im: {x2p[s.xml_id]: s.occupied for s in parse_xml(xml_index[im])} for im in images}


def add_rare_places(selection: Sequence[dict], table: Sequence[dict], states: dict,
                    places: Sequence[str] = RARE_PLACES, need: int = RARE_MIN_OCCUPIED,
                    max_missing: int = TRAIN_MAX_MISSING) -> list[dict]:
    """Correction 2 (Train seulement) : ajoute des images où une place rare est occupée,
    jusqu'à `need` exemples occupés par place ou jusqu'à épuisement des images admissibles.

    Règle déterministe : la plus grande nombre de places rares manquantes occupées, puis la date
    la moins représentée, puis la date, puis l'heure. Espacement >= MIN_SPACING_MIN dans la date.
    Chaque ajout porte origine « rare_R5 » et la liste des places rares occupées (motif)."""
    pool = [r for r in table if r["split"] == "train" and int(r["sans_etat"]) <= max_missing]
    sel = [dict(r) for r in selection]
    chosen = {r["image"] for r in sel}

    def occupied(rows, p):
        return sum(states[r["image"]].get(p) == 1 for r in rows)

    while True:
        lacking = [p for p in places if occupied(sel, p) < need]
        if not lacking:
            break
        cand = [r for r in pool if r["image"] not in chosen
                and any(states[r["image"]].get(p) == 1 for p in lacking)
                and all(abs(_minutes(r) - _minutes(c)) >= MIN_SPACING_MIN for c in sel if c["date"] == r["date"])]
        if not cand:
            break
        per_date = Counter(c["date"] for c in sel)
        best = min(cand, key=lambda r: (-sum(states[r["image"]].get(p) == 1 for p in lacking),
                                        per_date[r["date"]], r["date"], _minutes(r)))
        motif = " ".join(p for p in places if states[best["image"]].get(p) == 1)
        sel.append({**best, "origine": "rare_R5", "motif": motif})
        chosen.add(best["image"])
    return sorted(sel, key=lambda r: (r["date"], _minutes(r)))


# --------------------------------------------------------------------------- images de revue géométrique
REVIEW_STRATA = (   # (nom, nombre, filtre, clé de tri) ; occupation XML P001–P100 = indicateur seulement
    ("presque_vide", 2, lambda h, v: v <= 5 and h <= 7, lambda h, v: (v, h)),
    ("intermediaire", 2, lambda h, v: INTERMEDIATE[0] <= v <= INTERMEDIATE[1],
     lambda h, v: (abs(v - INTERMEDIATE_CENTER), h)),
    ("charge_midi", 2, lambda h, v: v >= 70 and 11 <= h <= 15, lambda h, v: (-v, h)),
    ("charge_soir", 2, lambda h, v: v >= 70 and h >= 17, lambda h, v: (-v, h)),
)


def select_review_images(table: Sequence[dict], excluded: Iterable[str]) -> list[dict]:
    """8 images (Train + Validation) pour la revue géométrique, par strate, de façon déterministe.

    - images complètes seulement (occupation P001–P100 connue, utilisée comme indicateur de
      parking vide / chargé ; AUCUN état n'est montré aux réviseurs) ;
    - `excluded` : images à ne pas montrer (sélection Validation et pilote) ;
    - diversité : à chaque choix, priorité à une météo, une date puis un split pas encore vus."""
    excluded = set(excluded)
    pool = [r for r in table if int(r["sans_etat"]) == 0 and r["image"] not in excluded]
    out: list[dict] = []
    for name, n, keep, key in REVIEW_STRATA:
        cand = [r for r in pool if keep(int(r["heure"]), float(r["taux_occupation"]))]
        for _ in range(n):
            cand = [r for r in cand if r["image"] not in {o["image"] for o in out}]
            if not cand:
                raise ValueError(f"Strate de revue vide : {name}")
            seen_m = Counter(o["meteo"] for o in out)
            seen_d = {o["date"] for o in out}
            seen_s = Counter(o["split"] for o in out)
            best = min(cand, key=lambda r: (seen_m[r["meteo"]], r["date"] in seen_d, seen_s[r["split"]],
                                            key(int(r["heure"]), float(r["taux_occupation"])), r["image"]))
            out.append({**best, "strate": name})
    if len({o["meteo"] for o in out}) < 2:
        raise ValueError("Les images de revue doivent couvrir au moins deux météos")
    return out


# --------------------------------------------------------------------------- archivage
ARCHIVED_FILES = ("selection_train.csv", "selection_valid.csv", "selection_rapport.md")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def archive_selections(output: Path, label: str) -> Path:
    """Copie les sélections actuelles dans historique/<label>/ avec leurs empreintes.

    N'écrase JAMAIS une archive : refuse si le dossier existe déjà."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", label):
        raise ValueError("Étiquette d'archive invalide")
    output = Path(output)
    dest = output / "historique" / label
    if dest.exists():
        raise FileExistsError(f"Archive déjà présente, jamais écrasée : {dest}")
    missing = [f for f in ARCHIVED_FILES if not (output / f).exists()]
    if missing:
        raise FileNotFoundError(f"Rien à archiver : {missing}")
    dest.mkdir(parents=True)
    sums = []
    for f in ARCHIVED_FILES:
        data = (output / f).read_bytes()
        (dest / f).write_bytes(data)
        sums.append(f"{hashlib.sha256(data).hexdigest()}  {f}")
    (dest / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return dest


def archived_hashes(output: Path) -> set[str]:
    out = set()
    for sums in (Path(output) / "historique").glob("*/SHA256SUMS"):
        out |= {line.split()[0] for line in sums.read_text(encoding="utf-8").splitlines() if line.strip()}
    return out


# --------------------------------------------------------------------------- pilote : contrôle aveugle et géométrie candidate
def blind_control_draw(pilot: Sequence[dict], xml_index: dict[str, Path], mapping: Sequence[dict]) -> list[dict]:
    """10 places P001–P100 par image pilote (graine fixe), parmi celles dont l'état XML existe.
    Le tirage n'écrit AUCUN état XML."""
    x2p = {int(r["xml_id"]): r["place_id"] for r in mapping}
    out = []
    for r in pilot:
        avail = sorted(x2p[s.xml_id] for s in parse_xml(xml_index[r["image"]]) if s.occupied is not None)
        rng = random.Random(f"{SEED_CONTROLE}:{r['image']}")
        for k, pid in enumerate(sorted(rng.sample(avail, N_CONTROLE)), 1):
            out.append(dict(image=r["image"], ordre=k, place_id=pid,
                            xml_id=next(x for x, p in x2p.items() if p == pid)))
    return out


def candidate_geometry(source: Path = DEFAULT_CANDIDATES_SOURCE, first: int = 101) -> dict:
    """Polygones candidats P101+ convertis en 1280×720 (statut « candidat », non validés)."""
    raw = Path(source).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    regions = []
    for r in data["regions"]:
        if int(r["id"][1:]) < first:
            continue
        pts = np.rint(to_1280(r["points"])).astype(int)
        pts[:, 0] = np.clip(pts[:, 0], 0, ORIG_W - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, ORIG_H - 1)
        regions.append(dict(id=r["id"], statut="candidat", points=pts.tolist()))
    try:
        source_name = Path(source).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        source_name = Path(source).name
    return dict(width=ORIG_W, height=ORIG_H, statut="candidat",
                source=source_name,
                source_sha256=hashlib.sha256(raw).hexdigest(),
                transformation="x * 2 ; y * 1.125 (inverse de x * 0.5 ; y * 640/720), arrondi",
                regions=regions)


# --------------------------------------------------------------------------- rapport
def _hour_bin(h: int) -> str:
    return "05-06h" if h <= 6 else "07-09h" if h <= 9 else "10-13h" if h <= 13 else "14-17h" if h <= 17 else "18-19h"


def _occ_bin(r: dict) -> str:
    v = _rate(r)
    return "inconnu" if v is None else "0-10" if v <= 10 else "11-40" if v <= 40 else "41-70" if v <= 70 else "71-100"


def _dist(rows, key) -> dict:
    c = Counter(key(r) for r in rows)
    return {k: c[k] / len(rows) for k in sorted(c)} if rows else {}


def tv_distance(a: dict, b: dict) -> float:
    return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))


def per_place_counts(selection: Sequence[dict], xml_index: dict[str, Path], mapping: Sequence[dict]) -> dict:
    x2p = {int(r["xml_id"]): r["place_id"] for r in mapping}
    c = defaultdict(Counter)
    for r in selection:
        for s in parse_xml(xml_index[r["image"]]):
            c[x2p[s.xml_id]]["inconnu" if s.occupied is None else s.occupied] += 1
    return c


ROWS = (("R1", 1, 22), ("R2", 23, 44), ("R3", 45, 66), ("R4", 67, 88), ("R5", 89, 100))   # de haut en bas


def _row_of(pid: str) -> str:
    n = int(pid[1:])
    return next(name for name, a, b in ROWS if a <= n <= b)


def _occupancy_by_row(rows: Sequence[dict], states: dict) -> dict:
    occ, known = Counter(), Counter()
    for r in rows:
        for pid, v in states[r["image"]].items():
            if v is not None:
                known[_row_of(pid)] += 1
                occ[_row_of(pid)] += v
    return {name: (occ[name] / known[name] if known[name] else float("nan")) for name, *_ in ROWS}


def representativity_report(table, selections: dict[str, list], states: dict,
                            removed: Sequence[dict] = ()) -> str:
    lines = ["# Rapport de sélection V3 (généré par `smartparking/pklot_raw.py`)", "",
             "Ne pas modifier à la main : relancer `python -m smartparking.pklot_raw construire`.",
             "Les versions précédentes sont archivées dans `historique/` (jamais écrasées).", "",
             "## Règles", "",
             f"- Heures cibles Train : {', '.join(str(t) for t in TRAIN_TARGETS_H)} h "
             f"(version initiale archivée : {', '.join(str(t) for t in TRAIN_TARGETS_H_V0)} h) ; "
             f"Validation : {', '.join(str(t) for t in VALID_TARGETS_H)} h.",
             f"- Une image par cible, à {MAX_TARGET_DISTANCE_MIN} min au plus de la cible, espacement >= {MIN_SPACING_MIN} min "
             "dans une même date ; égalité : moins d'états manquants, puis la plus ancienne.",
             f"- Une image d'occupation intermédiaire ({INTERMEDIATE[0]:.0f}–{INTERMEDIATE[1]:.0f} %) ajoutée par date "
             f"si aucune n'est déjà retenue (la plus proche de {INTERMEDIATE_CENTER:.0f} %).",
             f"- Train : images avec au plus {TRAIN_MAX_MISSING} places sans état (ces places sont exclues) ; "
             "Validation : images complètes seulement.",
             f"- Train seulement : ajouts « rare_R5 » tant que {' / '.join(RARE_PLACES)} ont moins de "
             f"{RARE_MIN_OCCUPIED} exemples occupés (choix d'après les états XML Train ; la Validation n'est "
             "jamais rééquilibrée).",
             "- Les 10 images du pilote font partie de la sélection Validation (origine « pilote » si ajoutées hors règle) ; "
             f"une image non pilote à moins de {MIN_SPACING_MIN} min d'une image pilote ajoutée est retirée.",
             "- Sélection entièrement déterministe (aucun tirage aléatoire) : relancer la commande redonne la même liste.", ""]
    if removed:
        lines += ["Images retirées par la règle d'espacement autour du pilote : "
                  + ", ".join(f"`{r['image']}`" for r in removed) + ".", ""]
    for split, sel in selections.items():
        pool = [r for r in table if r["split"] == split
                and int(r["sans_etat"]) <= (TRAIN_MAX_MISSING if split == "train" else VALID_MAX_MISSING)]
        lines += [f"## {split.capitalize()}", "",
                  f"- Images sélectionnées : **{len(sel)}** sur {len(pool)} disponibles "
                  f"({len({r['date'] for r in sel})} dates sur {len({r['date'] for r in pool})}).",
                  f"- Origines : {dict(sorted(Counter(r['origine'] for r in sel).items()))}.", "",
                  "« Disponibles » = distribution naturelle de toutes les images admissibles du split ; "
                  "« Sélection » = images retenues.", "",
                  "| Critère | Disponibles (naturel) | Sélection | Distance de variation totale |", "|---|---|---|---|"]
        for name, key in (("Heure", lambda r: _hour_bin(int(r["heure"]))), ("Occupation P001–P100 (%)", _occ_bin),
                          ("Météo", lambda r: r["meteo"]), ("Date", lambda r: r["date"])):
            a, b = _dist(pool, key), _dist(sel, key)
            fmt = (lambda d: f"{len(d)} valeurs") if name == "Date" else \
                (lambda d: ", ".join(f"{k} {v:.0%}" for k, v in d.items()))
            lines.append(f"| {name} | {fmt(a)} | {fmt(b)} | {tv_distance(a, b):.3f} |")
        ra, rb = _occupancy_by_row(pool, states), _occupancy_by_row(sel, states)
        lines += ["", "| Rangée (taux d'occupation XML) | Disponibles (naturel) | Sélection | Écart (points) |",
                  "|---|---|---|---|"]
        for name, a, b in ROWS:
            lines.append(f"| {name} (P{a:03d}–P{b:03d}) | {ra[name]:.1%} | {rb[name]:.1%} | "
                         f"{100 * (rb[name] - ra[name]):+.1f} |")
        per_date = Counter(r["date"] for r in sel)
        gaps = []
        for d in per_date:
            m = sorted(_minutes(r) for r in sel if r["date"] == d)
            gaps += [b - a for a, b in zip(m, m[1:])]
        counts = defaultdict(Counter)
        for r in sel:
            for pid, v in states[r["image"]].items():
                counts[pid]["inconnu" if v is None else v] += 1
        occ = [counts[p][1] for p in sorted(counts)]
        fre = [counts[p][0] for p in sorted(counts)]
        low = sorted(p for p in counts if counts[p][1] < 10)
        lines += ["",
                  f"- Images par date : {min(per_date.values())} à {max(per_date.values())} ; doublons : "
                  f"{len(sel) - len({r['image'] for r in sel})}.",
                  f"- Écart minimal entre deux images d'une même date : {min(gaps) if gaps else '—'} min.",
                  f"- Étiquettes XML P001–P100 : {sum(fre)} libres, {sum(occ)} occupées, "
                  f"{sum(counts[p]['inconnu'] for p in counts)} sans état (exclues).",
                  f"- Par place : occupées min {min(occ)} / médiane {statistics.median(occ):g} ; "
                  f"libres min {min(fre)} / médiane {statistics.median(fre):g}.",
                  "- Places rares : " + ", ".join(f"{p} {counts[p][1]} occupées" for p in RARE_PLACES) + ".",
                  f"- Places avec moins de 10 exemples occupés : {len(low)} {low}.", ""]
        added = [r for r in sel if r["origine"] == "rare_R5"]
        if added:
            lines += ["Ajouts « rare_R5 » (traçabilité) :", ""] + \
                     [f"- `{r['image']}` ({r['meteo']}, occupation {r['taux_occupation']} %) : {r['motif']} occupée(s)"
                      for r in added] + [""]
    lines += ["## Limites", "",
              "- La météo provient du nom de dossier de l'archive officielle (les images du 16/10 sont rangées "
              "dans le dossier du 16/09).",
              "- Les places P101+ n'ont pas encore d'étiquette : leur équilibre libre/occupé est inconnu.",
              "- Les ajouts « rare_R5 » sont des images du soir : ils augmentent légèrement la part du soir en Train.",
              "- La Validation contient peu d'images très sombres (voir README) : les conditions les plus sombres "
              "seront peu mesurées.",
              "- Les jours consécutifs placés dans des splits différents ne sont pas corrigés (voir README).", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- écriture
def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _csv_bytes(rows: Sequence[dict], fields: Sequence[str]) -> bytes:
    import io
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(fields), extrasaction="ignore", lineterminator="\r\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


TABLE_FIELDS = ("image", "date", "heure", "minute", "split", "meteo", "n_places", "sans_etat",
                "libres", "occupees", "taux_occupation", "dans_manifeste")
SELECTION_FIELDS = TABLE_FIELDS + ("origine", "motif")


def build_all(pklot_root: Path, output: Path = DEFAULT_OUTPUT, manifest: Path = DEFAULT_MANIFEST,
              v1_config: Path = DEFAULT_V1_CONFIG, candidates: Path = DEFAULT_CANDIDATES_SOURCE) -> dict:
    allowed, sources = load_allowed_dates(manifest)
    xml_index = index_xml(Path(pklot_root) / "xml_train_valid", allowed)
    geometry = check_fixed_geometry(xml_index.values())
    mapping = build_mapping(v1_boxes(v1_config), geometry)
    table = build_image_table(xml_index, allowed, sources)
    check_pilot(table)
    pools = [r for r in table if (r["split"] == "train" and int(r["sans_etat"]) <= TRAIN_MAX_MISSING)
             or (r["split"] == "valid" and int(r["sans_etat"]) <= VALID_MAX_MISSING)]
    states = place_states([r["image"] for r in pools], xml_index, mapping)
    sel_train = add_rare_places(select_split(table, "train", TRAIN_TARGETS_H, TRAIN_MAX_MISSING), table, states)
    sel_valid, removed = drop_too_close_to_pilot(
        add_pilot_to_validation(select_split(table, "valid", VALID_TARGETS_H, VALID_MAX_MISSING), table))
    for r in sel_train + sel_valid:
        r.setdefault("motif", "")
    if {r["image"] for r in sel_train} & {r["image"] for r in sel_valid}:
        raise RuntimeError("Image présente en Train et en Validation")
    pilot = pilot_rows(table)
    blind = blind_control_draw(pilot, xml_index, mapping)
    geo = candidate_geometry(candidates)
    review = select_review_images(table, {r["image"] for r in sel_valid} | {r["image"] for r in pilot})

    output = Path(output)
    archived = archived_hashes(output)
    report = representativity_report(table, {"train": sel_train, "valid": sel_valid}, states, removed)
    files = {
        output / "correspondance_p001_p100_xml.csv": (_csv_bytes(mapping, list(mapping[0])), False),
        output / "images_train_valid.csv": (_csv_bytes(table, TABLE_FIELDS), False),
        output / "selection_train.csv": (_csv_bytes(sel_train, SELECTION_FIELDS), False),
        output / "selection_valid.csv": (_csv_bytes(sel_valid, SELECTION_FIELDS), False),
        output / "selection_rapport.md": (report.encode("utf-8"), False),
        output / "pilote" / "selection_pilote.csv": (
            _csv_bytes(pilot, TABLE_FIELDS + ("strate_heure", "strate_occupation", "remarque")), False),
        output / "pilote" / "geometrie_candidates_1280.json": (json.dumps(geo, indent=1).encode("utf-8"), True),
        output / "pilote" / "controle_aveugle_tirage.csv": (
            _csv_bytes(blind, ("image", "ordre", "place_id", "xml_id")), False),
        output / "geometrie" / "images_revue.csv": (
            _csv_bytes(review, ("image", "date", "heure", "minute", "split", "meteo", "strate")), False),
    }
    # Vérifier TOUT avant d'écrire quoi que ce soit (pas d'état à moitié régénéré).
    # - géométrie candidate : jamais réécrite si son contenu (JSON) diffère ;
    # - sélections et rapport : modifiables seulement si la version actuelle est archivée ;
    # - autres fichiers dérivés des XML : doivent être identiques (contrôle de reproductibilité).
    changed = []
    for path, (data, protected) in files.items():
        if not path.exists():
            changed.append(path)
            continue
        old = path.read_bytes()
        same = (json.loads(old.decode("utf-8")) == json.loads(data.decode("utf-8"))) if protected else old == data
        if same:
            continue
        if protected:
            raise RuntimeError(f"{path.name} existe avec un autre contenu : réécriture automatique interdite")
        if path.name in ARCHIVED_FILES:
            if hashlib.sha256(old).hexdigest() not in archived:
                raise RuntimeError(f"{path.name} serait modifié sans archive : lancer d'abord « archiver »")
        else:
            raise RuntimeError(f"{path.name} : contenu différent d'une construction précédente (non reproductible ?)")
        changed.append(path)
    status = {}
    for path in files:
        if path in changed:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(files[path][0])
        status[path.relative_to(output).as_posix()] = "écrit" if path in changed else "inchangé"
    return dict(xml=len(xml_index), images=len(table), train=len(sel_train), valid=len(sel_valid),
                retirees_valid=[r["image"] for r in removed],
                rare_r5=[r["image"] for r in sel_train if r["origine"] == "rare_R5"],
                pilote=len(pilot), controle=len(blind), candidates=len(geo["regions"]),
                images_revue=[(r["image"], r["strate"], r["meteo"], r["split"]) for r in review],
                iou_min=min(r["iou_bbox_640"] for r in mapping), fichiers=status)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("construire", help="Génère les fichiers de préparation V3 (aucun apprentissage).")
    b.add_argument("--pklot-root", required=True, type=Path,
                   help="Dossier local contenant xml_train_valid/ (XML Train/Validation uniquement)")
    b.add_argument("--sortie", type=Path, default=DEFAULT_OUTPUT)
    a = sub.add_parser("archiver", help="Archive les sélections actuelles dans historique/<etiquette>/ (sans écraser).")
    a.add_argument("--etiquette", required=True)
    a.add_argument("--sortie", type=Path, default=DEFAULT_OUTPUT)
    args = ap.parse_args(argv)
    if args.cmd == "archiver":
        print(archive_selections(args.sortie, args.etiquette))
        return 0
    print(json.dumps(build_all(args.pklot_root, args.sortie), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
