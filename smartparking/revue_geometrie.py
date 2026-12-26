"""Revue géométrique V3 des places candidates P101–P256 (avant tout pilote d'annotation des états).

Principes (voir annotations/v3/geometrie/GUIDE_REVUE_GEOMETRIE.md) :
- les polygones candidats (annotations/v3/pilote/geometrie_candidates_1280.json) ne sont JAMAIS
  réécrits ; les extrapolations sont écrites dans un fichier de PROPOSITIONS séparé ;
- aucune géométrie n'est validée automatiquement : seul un réviseur humain décide, place par place
  (conserver l'original, adopter la proposition, corriger, rejeter) ;
- les contrôles géométriques produisent des ALERTES, jamais des décisions ;
- chaque réviseur a son propre dossier (revues/<id>/) : une session ne lit jamais les décisions
  d'un autre réviseur ; l'historique est en ajout seul et l'état courant s'en déduit (reprise) ;
- aucun état XML (libre/occupé) ni aucune prédiction n'est lu ou affiché ; seuls les CONTOURS des
  places XML P001–P100 servent de repère géométrique.

Usage :
    python -m smartparking.revue_geometrie propositions
    python -m smartparking.revue_geometrie figures --images-root <dossier PUCPR>
    python -m smartparking.revue_geometrie reviser --reviseur A --images-root <dossier PUCPR>
    python -m smartparking.revue_geometrie comparer          (après les DEUX revues seulement)
    python -m smartparking.revue_geometrie valider           (après l'arbitrage seulement)
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from smartparking.annotate_places import _atomic_csv, _format_points, _now, _parse_points, _read_csv, find_image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATIONS = ROOT / "annotations" / "v3"
W, H = 1280, 720

DECISIONS = ("conserver_original", "adopter_proposition", "corriger", "rejeter")
SOURCES = ("original", "extrapolation", "rangee", "manuel")
_REVIEWER = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

# Groupes de places candidates (rangées ou segments), d'après la géométrie candidate (voir tests).
ROW_GROUPS: dict[str, tuple[int, int]] = {
    "H1 (1re rangée du haut)": (101, 132),
    "H2 (2e rangée du haut)": (133, 162),
    "H3 (3e rangée du haut)": (163, 192),
    "H4 (4e rangée du haut)": (193, 224),
    "R1 gauche (prolongement)": (225, 232),
    "R2 gauche (prolongement)": (233, 238),
    "R2 droite (bout de rangée)": (239, 239),
    "R3 gauche (prolongement)": (240, 244),
    "R3 droite (bout de rangée)": (245, 245),
    "R4 gauche (prolongement)": (246, 247),
    "R4 droite (bout de rangée)": (248, 248),
    "R5 droite (rangée pavée)": (249, 256),
}
ROW_MODE_GROUPS = tuple(g for g in ROW_GROUPS if g.startswith("H"))   # mode rangée : P101–P224

# Prolongements extrapolés (correction 1a) : groupe -> (rangée XML, côté).
EXTRAPOLATION_SEGMENTS: dict[str, tuple[str, str]] = {
    "R1 gauche (prolongement)": ("R1", "gauche"),
    "R2 gauche (prolongement)": ("R2", "gauche"),
    "R2 droite (bout de rangée)": ("R2", "droite"),
    "R3 gauche (prolongement)": ("R3", "gauche"),
    "R3 droite (bout de rangée)": ("R3", "droite"),
    "R4 gauche (prolongement)": ("R4", "gauche"),
    "R4 droite (bout de rangée)": ("R4", "droite"),
}
# Avis visuel de l'étape 2 : à CONFIRMER par les réviseurs (jamais appliqué automatiquement).
REJECTION_PROPOSED = {
    "P239": "avis étape 2 : bout d'îlot, sur l'herbe",
    "P245": "avis étape 2 : bout d'îlot, sur l'herbe ; mord sur la voiture de P048",
    "P248": "avis étape 2 : bout d'îlot, sur l'herbe",
}
EXTRAPOLATION_WINDOW = 6          # places XML voisines utilisées pour l'ajustement linéaire
MAX_RMS_PX = 6.0                  # résidu maximal de l'ajustement (continuité justifiée)
MAX_SPACING_CV = 0.25             # régularité maximale de l'espacement dans la fenêtre
MIN_INSIDE_FRACTION = 0.6         # part minimale du polygone dans l'image

# Seuils des alertes (affichées, jamais décisives).
OVERLAP_IOU = 0.10
XML_OVERLAP_FRACTION = 0.15
ORIENTATION_DEG = 10.0
AREA_RATIO = (0.5, 2.0)
MIN_AREA_PX = 50.0
AGREEMENT_IOU = 0.80              # double revue : accord si IoU A/B >= 0,80


def group_of(pid: str) -> str:
    n = int(pid[1:])
    for g, (a, b) in ROW_GROUPS.items():
        if a <= n <= b:
            return g
    raise KeyError(f"Place hors des groupes candidats : {pid}")


def group_ids(group: str) -> list[str]:
    a, b = ROW_GROUPS[group]
    return [f"P{i:03d}" for i in range(a, b + 1)]


# --------------------------------------------------------------------------- géométrie de base
def as_points(pts) -> tuple:
    return tuple((int(round(float(x))), int(round(float(y)))) for x, y in pts)


def order_quad(pts) -> tuple:
    """Ordonne 4 sommets : haut-gauche, haut-droite, bas-droite, bas-gauche."""
    p = sorted(((float(x), float(y)) for x, y in pts), key=lambda q: (q[1], q[0]))
    if len(p) != 4:
        raise ValueError("Quatre sommets attendus")
    top = sorted(p[:2])
    bottom = sorted(p[2:])
    return (top[0], top[1], bottom[1], bottom[0])


def centroid(pts) -> tuple[float, float]:
    a = np.asarray(pts, dtype=float)
    return float(a[:, 0].mean()), float(a[:, 1].mean())


def polygon_area(pts) -> float:
    a = np.asarray(pts, dtype=float)
    x, y = a[:, 0], a[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _segments_cross(p1, p2, p3, p4) -> bool:
    d1, d2 = _cross(p3, p4, p1), _cross(p3, p4, p2)
    d3, d4 = _cross(p1, p2, p3), _cross(p1, p2, p4)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def is_self_intersecting(pts) -> bool:
    p = list(pts)
    n = len(p)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(i - j) in (1, n - 1):
                continue
            if _segments_cross(p[i], p[(i + 1) % n], p[j], p[(j + 1) % n]):
                return True
    return False


def is_convex(pts) -> bool:
    p = list(pts)
    n = len(p)
    signs = {np.sign(_cross(p[i], p[(i + 1) % n], p[(i + 2) % n])) for i in range(n)} - {0}
    return len(signs) <= 1


def _masks(a, b, scale: int = 4):
    import cv2
    pts = np.vstack([np.asarray(a, float), np.asarray(b, float)])
    x0, y0 = np.floor(pts.min(axis=0)) - 1
    x1, y1 = np.ceil(pts.max(axis=0)) + 1
    w, h = int((x1 - x0) * scale) + 1, int((y1 - y0) * scale) + 1
    out = []
    for poly in (a, b):
        m = np.zeros((h, w), np.uint8)
        q = np.rint((np.asarray(poly, float) - [x0, y0]) * scale).astype(np.int32)
        cv2.fillPoly(m, [q], 1)
        out.append(m.astype(bool))
    return out


def polygon_iou(a, b) -> float:
    ma, mb = _masks(a, b)
    union = np.logical_or(ma, mb).sum()
    return float(np.logical_and(ma, mb).sum() / union) if union else 0.0


def overlap_fraction(a, b) -> float:
    """Part de la surface de `a` recouverte par `b`."""
    ma, mb = _masks(a, b)
    return float(np.logical_and(ma, mb).sum() / ma.sum()) if ma.sum() else 0.0


def depth_angle(pts) -> float:
    """Angle (degrés) de l'axe « bas -> haut » de la place (milieu du bas vers milieu du haut)."""
    tl, tr, br, bl = order_quad(pts)
    dx = (tl[0] + tr[0]) / 2 - (bl[0] + br[0]) / 2
    dy = (tl[1] + tr[1]) / 2 - (bl[1] + br[1]) / 2
    return math.degrees(math.atan2(dx, -dy))


def clip_fraction_inside(pts, w: int = W, h: int = H) -> float:
    """Part de la surface du polygone située dans l'image (découpage Sutherland–Hodgman)."""
    poly = [tuple(map(float, p)) for p in pts]
    for edge in ((0, 0, 1), (0, w - 1, -1), (1, 0, 1), (1, h - 1, -1)):   # (axe, limite, sens)
        axis, lim, sgn = edge
        inside = lambda q: sgn * (q[axis] - lim) >= 0
        out = []
        for i, cur in enumerate(poly):
            prev = poly[i - 1]
            if inside(cur):
                if not inside(prev):
                    out.append(_intersect(prev, cur, axis, lim))
                out.append(cur)
            elif inside(prev):
                out.append(_intersect(prev, cur, axis, lim))
        poly = out
        if not poly:
            return 0.0
    full = polygon_area(pts)
    return polygon_area(poly) / full if full else 0.0


def _intersect(p, q, axis, lim):
    t = (lim - p[axis]) / (q[axis] - p[axis])
    return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))


# --------------------------------------------------------------------------- entrées
def load_candidates(annotations: Path = DEFAULT_ANNOTATIONS) -> dict[str, tuple]:
    geo = json.loads((Path(annotations) / "pilote" / "geometrie_candidates_1280.json").read_text(encoding="utf-8"))
    return {r["id"]: as_points(r["points"]) for r in geo["regions"]}


def load_xml_polygons(annotations: Path = DEFAULT_ANNOTATIONS) -> dict[str, tuple]:
    """Contours XML de P001–P100 en 1280×720 (géométrie seulement, AUCUN état)."""
    return {r["place_id"]: _parse_points(r["xml_points_1280"])
            for r in _read_csv(Path(annotations) / "correspondance_p001_p100_xml.csv")}


def xml_rows(xml_polys: dict[str, tuple], gap: float = 20.0) -> dict[str, list[str]]:
    """Rangées XML R1..R5 (de haut en bas) par regroupement des ordonnées des centres ;
    chaque rangée est triée de gauche à droite."""
    items = sorted(xml_polys, key=lambda p: centroid(xml_polys[p])[1])
    rows, cur, last = [], [], None
    for pid in items:
        y = centroid(xml_polys[pid])[1]
        if last is not None and y - last > gap:
            rows.append(cur)
            cur = []
        cur.append(pid)
        last = y
    rows.append(cur)
    return {f"R{i}": sorted(r, key=lambda p: centroid(xml_polys[p])[0]) for i, r in enumerate(rows, 1)}


def load_proposals(annotations: Path = DEFAULT_ANNOTATIONS) -> dict[str, dict]:
    path = Path(annotations) / "geometrie" / "propositions_extrapolees_1280.json"
    if not path.exists():
        return {}
    return {r["id"]: r for r in json.loads(path.read_text(encoding="utf-8"))["propositions"]}


def load_review_images(annotations: Path = DEFAULT_ANNOTATIONS) -> list[dict]:
    rows = _read_csv(Path(annotations) / "geometrie" / "images_revue.csv")
    if not rows:
        raise ValueError("images_revue.csv absent : lancer smartparking.pklot_raw construire")
    return rows


# --------------------------------------------------------------------------- extrapolation (1a)
def extrapolate_row(row_quads: Sequence, side: str, k: int, window: int = EXTRAPOLATION_WINDOW) -> dict:
    """Prolonge une rangée de `k` places du côté `side` par ajustement linéaire de chaque sommet
    sur les `window` places voisines de l'extrémité. Renvoie les polygones et les diagnostics."""
    quads = [order_quad(q) for q in sorted(row_quads, key=lambda q: centroid(q)[0])]
    if len(quads) < 3:
        raise ValueError("Au moins trois places voisines sont nécessaires")
    win = quads[:window] if side == "gauche" else quads[-window:]
    m = len(win)
    idx = np.arange(m, dtype=float)
    data = np.array([[c for p in q for c in p] for q in win])          # m × 8
    A = np.vstack([idx, np.ones(m)]).T
    coef, *_ = np.linalg.lstsq(A, data, rcond=None)                     # 2 × 8
    rms = float(np.sqrt(np.mean((A @ coef - data) ** 2)))
    cx = [centroid(q)[0] for q in win]
    gaps = np.diff(cx)
    cv = float(np.std(gaps) / np.mean(gaps)) if len(gaps) and np.mean(gaps) > 0 else float("inf")
    targets = [-(j + 1) for j in range(k)] if side == "gauche" else [m + j for j in range(k)]
    polys = [tuple((float(v[2 * i]), float(v[2 * i + 1])) for i in range(4))
             for v in (np.array([t, 1.0]) @ coef for t in targets)]
    return dict(polygons=polys, rms_px=rms, cv_espacement=cv, fenetre=m,
                continuite_justifiee=bool(rms <= MAX_RMS_PX and cv <= MAX_SPACING_CV))


def build_proposals(candidates: dict[str, tuple], xml_polys: dict[str, tuple]) -> dict:
    """Propositions (NON validées) pour P225–P248. Le fichier candidat n'est pas modifié."""
    rows = xml_rows(xml_polys)
    out = []
    for group, (row, side) in EXTRAPOLATION_SEGMENTS.items():
        ids = group_ids(group)
        end = rows[row][0] if side == "gauche" else rows[row][-1]
        ex = centroid(xml_polys[end])
        # rang 1 = place candidate la plus proche de l'extrémité de la rangée XML
        ordered = sorted(ids, key=lambda p: abs(centroid(candidates[p])[0] - ex[0]))
        res = extrapolate_row([xml_polys[p] for p in rows[row]], side, len(ordered))
        for rank, (pid, poly) in enumerate(zip(ordered, res["polygons"]), 1):
            frac = clip_fraction_inside(poly)
            entry = dict(id=pid, statut="proposition_non_validee", source="extrapolation_xml",
                         rangee_xml=row, cote=side, rang=rank, extremite_xml=end,
                         fenetre=res["fenetre"], residu_rms_px=round(res["rms_px"], 2),
                         cv_espacement=round(res["cv_espacement"], 3),
                         continuite_justifiee=res["continuite_justifiee"],
                         part_dans_image=round(frac, 3), rogne_au_bord=False,
                         points_bruts=[[round(x, 1), round(y, 1)] for x, y in poly], points=None, motif="")
            if not res["continuite_justifiee"]:
                entry.update(statut="non_propose", motif="continuité non justifiée (résidu ou espacement irrégulier)")
            elif frac < MIN_INSIDE_FRACTION:
                entry.update(statut="non_propose", motif="place majoritairement hors de l'image")
            else:
                clamped = [[min(W - 1, max(0, int(round(x)))), min(H - 1, max(0, int(round(y))))] for x, y in poly]
                entry["rogne_au_bord"] = clamped != [[int(round(x)), int(round(y))] for x, y in poly]
                entry["points"] = clamped
            if pid in REJECTION_PROPOSED:
                entry.update(statut="rejet_propose", motif=REJECTION_PROPOSED[pid])
            out.append(entry)
    out.sort(key=lambda r: r["id"])
    return dict(width=W, height=H,
                avertissement="PROPOSITIONS NON VALIDÉES : à confirmer, corriger ou rejeter par un réviseur humain.",
                methode=(f"ajustement linéaire de chaque sommet sur les {EXTRAPOLATION_WINDOW} places XML voisines de "
                         f"l'extrémité de la rangée ; continuité justifiée si résidu <= {MAX_RMS_PX} px et "
                         f"coefficient de variation de l'espacement <= {MAX_SPACING_CV}"),
                propositions=out)


def write_proposals(annotations: Path = DEFAULT_ANNOTATIONS) -> tuple[Path, str]:
    """Écrit le fichier de propositions ; refuse d'écraser un contenu différent."""
    annotations = Path(annotations)
    data = build_proposals(load_candidates(annotations), load_xml_polygons(annotations))
    path = annotations / "geometrie" / "propositions_extrapolees_1280.json"
    text = json.dumps(data, indent=1, ensure_ascii=False)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) == json.loads(text):
            return path, "inchangé"
        raise RuntimeError(f"{path.name} existe avec un autre contenu : réécriture automatique interdite")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path, "écrit"


# --------------------------------------------------------------------------- mode rangée (1b)
def row_polygons(corners, n: int) -> list[tuple]:
    """Découpe le quadrilatère (haut-gauche, haut-droite, bas-droite, bas-gauche) en `n` places
    par homographie (la perspective rétrécit les places éloignées)."""
    import cv2
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 40:
        raise ValueError("Nombre de places entre 1 et 40 attendu")
    c = np.asarray(corners, dtype=np.float32)
    if c.shape != (4, 2) or is_self_intersecting(c.tolist()) or not is_convex(c.tolist()):
        raise ValueError("Quatre coins formant un quadrilatère convexe attendus (HG, HD, BD, BG)")
    if polygon_area(c) < MIN_AREA_PX:
        raise ValueError("Quadrilatère trop petit")
    src = np.float32([[0, 0], [n, 0], [n, 1], [0, 1]])
    M = cv2.getPerspectiveTransform(src, c)
    out = []
    for j in range(n):
        q = np.float32([[[j, 0], [j + 1, 0], [j + 1, 1], [j, 1]]])
        out.append(tuple(map(tuple, cv2.perspectiveTransform(q, M)[0].astype(float))))
    return out


# --------------------------------------------------------------------------- contrôles (alertes)
@dataclass(frozen=True)
class Alert:
    code: str
    bloquant: bool
    message: str


def check_polygon(pid: str, pts, others: dict[str, tuple], xml_polys: dict[str, tuple]) -> list[Alert]:
    """Alertes géométriques pour `pid`. `others` : polygones courants des autres places candidates
    NON rejetées. Les alertes non bloquantes n'empêchent aucune décision."""
    alerts: list[Alert] = []
    pts = [tuple(map(float, p)) for p in pts]
    if len(pts) != 4:
        return [Alert("sommets", True, "Quatre sommets attendus")]
    if any(not (0 <= x <= W - 1 and 0 <= y <= H - 1) for x, y in pts):
        alerts.append(Alert("hors_image", True, "Un sommet est hors de l'image 1280×720"))
    if is_self_intersecting(pts):
        alerts.append(Alert("croise", True, "Polygone croisé (sommets dans le désordre)"))
    area = polygon_area(pts)
    if area < MIN_AREA_PX:
        alerts.append(Alert("surface_nulle", True, f"Surface quasi nulle ({area:.0f} px²)"))
    if any(a.bloquant for a in alerts):
        return alerts
    if not is_convex(pts):
        alerts.append(Alert("non_convexe", False, "Polygone non convexe"))
    c = centroid(pts)
    near = sorted((p for p in others if p != pid), key=lambda p: math.dist(c, centroid(others[p])))[:6]
    for p in near:
        iou = polygon_iou(pts, others[p])
        if iou > OVERLAP_IOU:
            alerts.append(Alert("chevauchement", False, f"Chevauche {p} (IoU {iou:.2f})"))
    for p in sorted(xml_polys, key=lambda q: math.dist(c, centroid(xml_polys[q])))[:4]:
        f = overlap_fraction(pts, xml_polys[p])
        if f > XML_OVERLAP_FRACTION:
            alerts.append(Alert("chevauchement_xml", False, f"Recouvre la place XML {p} à {f:.0%}"))
    # voisines pour l'orientation et la surface : même groupe d'abord (jamais la rangée d'en face),
    # complétées par les contours XML les plus proches pour les groupes d'une seule place.
    same = {p: others[p] for p in others if p != pid and _same_group(p, pid)}
    nb = sorted(same, key=lambda q: math.dist(c, centroid(same[q])))[:2]
    refs = dict(same)
    if len(nb) < 2:
        extra = sorted(xml_polys, key=lambda q: math.dist(c, centroid(xml_polys[q])))[:2 - len(nb)]
        refs.update({q: xml_polys[q] for q in extra})
        nb += extra
    if nb:
        ang = float(np.median([depth_angle(refs[q]) for q in nb]))
        d = abs(depth_angle(pts) - ang)
        if d > ORIENTATION_DEG:
            alerts.append(Alert("orientation", False, f"Orientation à {d:.0f}° des voisines ({', '.join(nb)})"))
        med = float(np.median([polygon_area(refs[q]) for q in nb]))
        if med > 0 and not AREA_RATIO[0] <= area / med <= AREA_RATIO[1]:
            alerts.append(Alert("surface_atypique", False, f"Surface {area / med:.1f} × celle des voisines"))
    return alerts


def _same_group(a: str, b: str) -> bool:
    try:
        return group_of(a) == group_of(b)
    except KeyError:
        return False


# --------------------------------------------------------------------------- session de revue
HISTORY_FIELDS = ("seq", "horodatage", "reviseur", "place_id", "action", "source", "points_avant",
                  "points_apres", "decision", "commentaire", "alertes", "details")
STATE_FIELDS = ("place_id", "groupe", "source", "points", "points_origine", "decision", "commentaire",
                "alertes", "reviseur", "derniere_action")


def reviewer_dir(out_root: Path, reviewer: str) -> Path:
    if not _REVIEWER.match(reviewer or ""):
        raise ValueError("Identifiant de réviseur requis (lettres, chiffres, - ou _)")
    return Path(out_root) / "revues" / reviewer


class ReviewSession:
    """Revue d'UN réviseur. L'historique (ajout seul) est la source de vérité ; l'état courant
    (decisions.csv) en est déduit et réécrit après chaque action."""

    def __init__(self, reviewer: str, candidates: dict[str, tuple], proposals: dict[str, dict],
                 xml_polys: dict[str, tuple], out_root: Path):
        self.dir = reviewer_dir(out_root, reviewer)
        self.reviewer = reviewer
        self.candidates = {p: as_points(v) for p, v in sorted(candidates.items())}
        self.proposals = {p: as_points(r["points"]) for p, r in proposals.items() if r.get("points")}
        self.proposal_info = dict(proposals)
        self.xml_polys = dict(xml_polys)
        self.state: dict[str, dict] = {p: self._initial(p) for p in self.candidates}
        self._seq = 0
        self._replay()

    # fichiers
    @property
    def history_path(self) -> Path:
        return self.dir / "historique.csv"

    @property
    def state_path(self) -> Path:
        return self.dir / "decisions.csv"

    def _initial(self, pid: str) -> dict:
        return dict(points=self.candidates[pid], source="original", decision=None, commentaire="",
                    alertes="", derniere_action="")

    def _replay(self) -> None:
        for r in _read_csv(self.history_path):
            if r["reviseur"] != self.reviewer:
                raise ValueError(f"Historique d'un autre réviseur ({r['reviseur']}) dans {self.dir}")
            if r["place_id"] not in self.state:
                raise ValueError(f"Place inconnue dans l'historique : {r['place_id']}")
            self.state[r["place_id"]] = dict(points=_parse_points(r["points_apres"]), source=r["source"],
                                            decision=r["decision"] or None, commentaire=r["commentaire"],
                                            alertes=r["alertes"], derniere_action=r["action"])
            self._seq = int(r["seq"])
        if self._seq:
            self._save_state()

    def _record(self, pid: str, action: str, points, source: str, decision: Optional[str],
                commentaire: str = "", details: str = "") -> None:
        before = self.state[pid]
        pts = as_points(points)
        alerts = "" if decision == "rejeter" else " | ".join(
            f"{'BLOQUANT ' if a.bloquant else ''}{a.message}" for a in self.alerts(pid, pts))
        self._seq += 1
        row = dict(seq=self._seq, horodatage=_now(), reviseur=self.reviewer, place_id=pid, action=action,
                   source=source, points_avant=_format_points(before["points"]), points_apres=_format_points(pts),
                   decision=decision or "", commentaire=commentaire, alertes=alerts, details=details)
        self.dir.mkdir(parents=True, exist_ok=True)
        new = not self.history_path.exists()
        with open(self.history_path, "a", newline="", encoding="utf-8") as f:     # ajout seul
            w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        self.state[pid] = dict(points=pts, source=source, decision=decision, commentaire=commentaire,
                               alertes=alerts, derniere_action=action)
        self._save_state()

    def _save_state(self) -> None:
        rows = [dict(place_id=p, groupe=group_of(p), source=s["source"], points=_format_points(s["points"]),
                     points_origine=_format_points(self.candidates[p]), decision=s["decision"] or "",
                     commentaire=s["commentaire"], alertes=s["alertes"], reviseur=self.reviewer,
                     derniere_action=s["derniere_action"]) for p, s in self.state.items()]
        _atomic_csv(self.state_path, STATE_FIELDS, rows)

    # consultation
    def points(self, pid: str) -> tuple:
        return self.state[pid]["points"]

    def others(self, pid: str) -> dict[str, tuple]:
        return {p: s["points"] for p, s in self.state.items() if p != pid and s["decision"] != "rejeter"}

    def alerts(self, pid: str, pts=None) -> list[Alert]:
        return check_polygon(pid, pts if pts is not None else self.points(pid), self.others(pid), self.xml_polys)

    def progress(self) -> dict:
        dec = [s["decision"] for s in self.state.values()]
        return dict(total=len(dec), a_revoir=dec.count(None), **{d: dec.count(d) for d in DECISIONS})

    def next_pending(self, after: Optional[str] = None) -> Optional[str]:
        ids = list(self.state)
        start = ids.index(after) + 1 if after in ids else 0
        for pid in ids[start:] + ids[:start]:
            if self.state[pid]["decision"] is None:
                return pid
        return None

    # actions sur la géométrie de travail (la décision est remise à « à revoir »)
    def show_original(self, pid: str) -> None:
        self._record(pid, "afficher_original", self.candidates[pid], "original", None)

    def show_proposal(self, pid: str) -> None:
        if pid not in self.proposals:
            raise ValueError(f"Aucune proposition d'extrapolation pour {pid}")
        self._record(pid, "afficher_proposition", self.proposals[pid], "extrapolation", None)

    def set_points(self, pid: str, points) -> None:
        pts = as_points(points)
        if len(pts) != 4:
            raise ValueError("Quatre sommets attendus")
        self._record(pid, "deplacer_sommets", pts, "manuel", None)

    def apply_row(self, group: str, first: str, corners, n: int) -> list[str]:
        """Mode rangée : n polygones générés à partir de 4 coins saisis par le réviseur, affectés
        aux identifiants first, first+1, ... du même groupe. Aucune décision n'est prise."""
        if group not in ROW_MODE_GROUPS:
            raise ValueError("Mode rangée réservé aux rangées du haut (P101–P224)")
        ids = group_ids(group)
        if first not in ids:
            raise ValueError(f"{first} n'appartient pas au groupe {group}")
        k = ids.index(first)
        if k + n > len(ids):
            raise ValueError(f"{n} places dépassent les identifiants du groupe ({len(ids) - k} disponibles) : "
                             "signaler le nombre réel en commentaire")
        polys = row_polygons(corners, n)
        targets = ids[k:k + n]
        detail = f"coins={_format_points(as_points(corners))} ; n={n} ; premiere={first}"
        for pid, poly in zip(targets, polys):
            self._record(pid, "mode_rangee", order_quad(poly), "rangee", None, details=detail)
        return targets

    def undo(self, pid: str) -> None:
        """Revient à l'état précédant la dernière action sur `pid` (consigné comme une action)."""
        rows = [r for r in _read_csv(self.history_path) if r["place_id"] == pid]
        if not rows:
            raise ValueError("Rien à annuler pour cette place")
        last = rows[-1]
        prev = rows[-2] if len(rows) > 1 else None
        pts = _parse_points(last["points_avant"])
        if prev is None:
            self._record(pid, "annulation", pts, "original", None, details=f"annule seq {last['seq']}")
        else:
            self._record(pid, "annulation", pts, prev["source"], prev["decision"] or None, prev["commentaire"],
                         details=f"annule seq {last['seq']}")

    # décisions
    def decide(self, pid: str, decision: str, commentaire: str = "") -> None:
        if decision not in DECISIONS:
            raise ValueError(f"Décision autorisée : {DECISIONS}")
        s = self.state[pid]
        commentaire = (commentaire or "").strip()
        if decision == "rejeter":
            if not commentaire:
                raise ValueError("Un rejet doit être motivé (commentaire obligatoire)")
            self._record(pid, "decision", s["points"], s["source"], decision, commentaire)
            return
        if decision == "conserver_original":
            pts, src = self.candidates[pid], "original"
        elif decision == "adopter_proposition":
            if s["source"] not in ("extrapolation", "rangee"):
                raise ValueError("Afficher d'abord une proposition (extrapolation ou mode rangée)")
            pts, src = s["points"], s["source"]
        else:  # corriger
            if s["source"] != "manuel":
                raise ValueError("« Corriger » suppose des sommets déplacés à la main")
            pts, src = s["points"], "manuel"
        blocking = [a for a in self.alerts(pid, pts) if a.bloquant]
        if blocking:
            raise ValueError("Géométrie invalide : " + " ; ".join(a.message for a in blocking))
        self._record(pid, "decision", pts, src, decision, commentaire)


# --------------------------------------------------------------------------- double revue (après coup)
def load_state(out_root: Path, reviewer: str) -> dict[str, dict]:
    rows = _read_csv(reviewer_dir(out_root, reviewer) / "decisions.csv")
    return {r["place_id"]: dict(points=_parse_points(r["points"]), decision=r["decision"] or None,
                                source=r["source"], commentaire=r["commentaire"]) for r in rows}


def compare_reviews(a: dict[str, dict], b: dict[str, dict], threshold: float = AGREEMENT_IOU) -> list[dict]:
    """Une ligne par place : accord ou désaccord entre deux revues INDÉPENDANTES."""
    out = []
    for pid in sorted(set(a) | set(b)):
        da = a.get(pid, {}).get("decision")
        db = b.get(pid, {}).get("decision")
        row = dict(place_id=pid, decision_a=da or "", decision_b=db or "", iou="", accord=0, motif="")
        if da is None or db is None:
            row["motif"] = "revue incomplète"
        elif (da == "rejeter") != (db == "rejeter"):
            row["motif"] = "l'un rejette, l'autre retient"
        elif da == "rejeter":
            row.update(accord=1, motif="rejet commun")
        else:
            iou = polygon_iou(a[pid]["points"], b[pid]["points"])
            row["iou"] = round(iou, 3)
            row.update(accord=int(iou >= threshold),
                       motif="polygones concordants" if iou >= threshold else f"IoU < {threshold}")
        out.append(row)
    return out


def retained_places(a: dict[str, dict], b: dict[str, dict], arbitrage: dict[str, dict]) -> dict[str, tuple]:
    """Places retenues après double revue : accord (retenue par A et B, IoU >= seuil) -> moyenne des
    sommets ; désaccord -> décision d'arbitrage obligatoire ; rejet ou désaccord non arbitré -> exclue."""
    keep = {}
    for row in compare_reviews(a, b):
        pid = row["place_id"]
        if row["accord"] and row["decision_a"] != "rejeter":
            pa = np.asarray(order_quad(a[pid]["points"]))
            pb = np.asarray(order_quad(b[pid]["points"]))
            keep[pid] = as_points((pa + pb) / 2)
        elif not row["accord"]:
            arb = arbitrage.get(pid)
            if arb and arb.get("decision") == "retenir" and arb.get("points"):
                keep[pid] = as_points(arb["points"])
    return keep


ARBITRATION_FIELDS = ("place_id", "motif", "decision_a", "decision_b", "iou", "decision", "source_points",
                      "points", "arbitres", "commentaire")
VALIDATED_NAME = "places_validees_1280.json"


def write_comparison(annotations: Path, reviewers=("A", "B")) -> tuple[Path, Path, list[str]]:
    """Écrit desaccords.csv (toutes les places) et, s'il n'existe pas, le modèle arbitrage.csv
    (désaccords seulement, colonnes de décision VIDES). Un arbitrage existant n'est jamais réécrit :
    les désaccords qui n'y figurent pas sont renvoyés."""
    out_root = Path(annotations) / "geometrie"
    a, b = (load_state(out_root, r) for r in reviewers)
    if not a or not b:
        raise ValueError("Les deux revues doivent exister avant la comparaison")
    rows = compare_reviews(a, b)
    path = out_root / "desaccords.csv"
    _atomic_csv(path, ("place_id", "decision_a", "decision_b", "iou", "accord", "motif"), rows)
    todo = [r for r in rows if not r["accord"]]
    arb = out_root / "arbitrage.csv"
    if not arb.exists():
        _atomic_csv(arb, ARBITRATION_FIELDS, [dict(place_id=r["place_id"], motif=r["motif"], decision_a=r["decision_a"],
                                                   decision_b=r["decision_b"], iou=r["iou"], decision="",
                                                   source_points="", points="", arbitres="", commentaire="")
                                              for r in todo])
        missing = []
    else:
        known = {r["place_id"] for r in _read_csv(arb)}
        missing = [r["place_id"] for r in todo if r["place_id"] not in known]
    return path, arb, missing


def load_arbitration(path: Path, a: dict, b: dict) -> dict[str, dict]:
    """Lit arbitrage.csv rempli par les arbitres. decision : « retenir » ou « exclure » (vide = non
    arbitré -> place exclue) ; source_points : A, B ou manuel (alors `points` = « x y;x y;x y;x y »)."""
    out = {}
    for r in _read_csv(path):
        pid, dec = r["place_id"], r["decision"].strip()
        if not dec:
            continue
        if dec not in ("retenir", "exclure"):
            raise ValueError(f"{pid} : décision d'arbitrage « retenir » ou « exclure » attendue")
        if not r["arbitres"].strip():
            raise ValueError(f"{pid} : noms des arbitres obligatoires")
        entry = dict(decision=dec, points=None, arbitres=r["arbitres"].strip(), commentaire=r["commentaire"])
        if dec == "retenir":
            src = r["source_points"].strip()
            if src == "A":
                entry["points"] = a[pid]["points"]
            elif src == "B":
                entry["points"] = b[pid]["points"]
            elif src == "manuel":
                entry["points"] = _parse_points(r["points"])
            else:
                raise ValueError(f"{pid} : source_points A, B ou manuel attendue")
        out[pid] = entry
    return out


def build_validated(a: dict, b: dict, arbitration: dict[str, dict], candidate_ids: Sequence[str]) -> dict:
    """Géométrie validée : accord A/B ou arbitrage « retenir ». Refuse une revue incomplète et toute
    géométrie retenue invalide (hors image, croisée). Les exclusions sont listées avec leur motif."""
    for name, st in (("A", a), ("B", b)):
        missing = [p for p in candidate_ids if st.get(p, {}).get("decision") is None]
        if missing:
            raise ValueError(f"Revue {name} incomplète : {len(missing)} place(s) sans décision ({missing[:5]}...)")
    kept = retained_places(a, b, arbitration)
    rows = {r["place_id"]: r for r in compare_reviews(a, b)}
    places, excluded = [], []
    for pid in candidate_ids:
        if pid in kept:
            pts = order_quad(kept[pid])
            bad = [al for al in check_polygon(pid, pts, {}, {}) if al.bloquant]
            if bad:
                raise ValueError(f"{pid} : géométrie retenue invalide ({bad[0].message})")
            places.append(dict(id=pid, points=[list(map(int, map(round, p))) for p in pts],
                               origine="accord" if rows[pid]["accord"] else "arbitrage"))
        else:
            r = rows[pid]
            motif = "rejet commun" if r["accord"] else (
                "arbitrage : exclure" if arbitration.get(pid, {}).get("decision") == "exclure" else "désaccord non arbitré")
            excluded.append(dict(id=pid, motif=motif))
    return dict(width=W, height=H, statut="valide_apres_double_revue", places=places, exclues=excluded)


def write_validated(annotations: Path, reviewers=("A", "B")) -> tuple[Path, str]:
    """Écrit geometrie/places_validees_1280.json (jamais écrasé si le contenu diffère)."""
    import hashlib
    annotations = Path(annotations)
    out_root = annotations / "geometrie"
    a, b = (load_state(out_root, r) for r in reviewers)
    arb_path = out_root / "arbitrage.csv"
    if not arb_path.exists():
        raise ValueError("Lancer d'abord « comparer » puis faire remplir arbitrage.csv")
    data = build_validated(a, b, load_arbitration(arb_path, a, b), sorted(load_candidates(annotations)))
    sources = [reviewer_dir(out_root, r) / "decisions.csv" for r in reviewers] + [arb_path]
    data["sources_sha256"] = {f.relative_to(annotations).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                              for f in sources}
    path = out_root / VALIDATED_NAME
    text = json.dumps(data, indent=1, ensure_ascii=False)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) == json.loads(text):
            return path, "inchangé"
        raise RuntimeError(f"{path.name} existe avec un autre contenu : réécriture automatique interdite "
                           "(archiver l'ancienne version et la retirer explicitement)")
    path.write_text(text, encoding="utf-8")
    return path, "écrit"


# --------------------------------------------------------------------------- figures
def read_bgr(path: Path):
    import cv2
    img = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape[:2] != (H, W):
        raise ValueError(f"Image originale 1280×720 attendue : {path}")
    return img


def proposals_figure(images: Sequence[tuple[str, np.ndarray]], candidates: dict, proposals: dict,
                     xml_polys: dict, out: Path) -> Path:
    """Avant (candidats d'origine) / après (propositions) sur plusieurs images, zones gauche et droite."""
    import cv2
    zones = (("gauche", (0, 160, 340, 500)), ("droite", (1030, 230, 1210, 500)))
    tiles = []
    for name, img in images:
        row = []
        for zname, (x0, y0, x1, y1) in zones:
            for mode in ("avant", "apres"):
                v = img.copy()
                for p in xml_polys.values():
                    cv2.polylines(v, [np.int32(p)], True, (149, 201, 54), 1, cv2.LINE_AA)
                for pid, pts in candidates.items():
                    if not 225 <= int(pid[1:]) <= 248:
                        continue
                    if mode == "avant":
                        cv2.polylines(v, [np.int32(pts)], True, (232, 183, 112), 2, cv2.LINE_AA)
                    else:
                        pr = proposals.get(pid, {})
                        poly = pr.get("points") or pr.get("points_bruts")
                        if poly is None:
                            continue
                        color = (90, 90, 240) if pr["statut"] == "rejet_propose" else (35, 166, 245)
                        cv2.polylines(v, [np.int32(np.rint(poly))], True, color, 2, cv2.LINE_AA)
                    c = centroid(pts if mode == "avant" else (proposals.get(pid, {}).get("points") or pts))
                    cv2.putText(v, pid[1:], (int(c[0]) - 10, int(c[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                (255, 255, 255), 1, cv2.LINE_AA)
                crop = cv2.resize(v[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                label = f"{zname} - {'AVANT (candidats)' if mode == 'avant' else 'APRES (propositions)'}"
                cv2.rectangle(crop, (0, 0), (crop.shape[1], 22), (20, 20, 20), -1)
                cv2.putText(crop, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 242, 234), 1, cv2.LINE_AA)
                row.append(crop)
        title = np.full((24, sum(t.shape[1] + 6 for t in row), 3), (16, 27, 42), np.uint8)
        cv2.putText(title, name, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 242, 234), 1, cv2.LINE_AA)
        hmax = max(t.shape[0] for t in row)
        row = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(16, 27, 42))
               for t in row]
        tiles.append(np.vstack([title, np.hstack(row)]))
    wmax = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 6, 0, wmax - t.shape[1], cv2.BORDER_CONSTANT, value=(16, 27, 42))
             for t in tiles]
    legend = np.full((30, wmax, 3), (16, 27, 42), np.uint8)
    for i, (txt, col) in enumerate((("contours XML P001-P100 (repere)", (149, 201, 54)),
                                     ("candidat d'origine", (232, 183, 112)),
                                     ("proposition extrapolee (non validee)", (35, 166, 245)),
                                     ("rejet propose (a confirmer)", (90, 90, 240)))):
        x = 10 + i * 330
        cv2.rectangle(legend, (x, 9), (x + 18, 21), col, -1)
        cv2.putText(legend, txt, (x + 26, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 242, 234), 1, cv2.LINE_AA)
    fig = np.vstack([legend] + tiles)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", fig, [cv2.IMWRITE_JPEG_QUALITY, 85])
    out.write_bytes(buf.tobytes())
    return out


# --------------------------------------------------------------------------- interface Tkinter
GEO_COLORS = {None: "#70B7E8", "conserver_original": "#36C995", "adopter_proposition": "#36C995",
              "corriger": "#36C995", "rejeter": "#808080"}
STATUS_TEXT = {None: "à revoir", "conserver_original": "original conservé", "adopter_proposition": "proposition adoptée",
               "corriger": "corrigée", "rejeter": "rejetée"}


def _png_photo(tk, cv2, img):
    ok, png = cv2.imencode(".png", img)
    return tk.PhotoImage(data=base64.b64encode(png.tobytes()).decode("ascii"))


class ReviewApp:  # pragma: no cover - interface graphique, vérifiée à la main
    def __init__(self, root, session: ReviewSession, images: list[dict], images_root: Path):
        import tkinter as tk
        from tkinter import ttk
        import cv2

        self.tk, self.ttk, self.cv2 = tk, ttk, cv2
        self.root, self.s = root, session
        self.meta = images
        self.bgr = [read_bgr(find_image(images_root, r["image"])) for r in images]
        self.main_img = 0
        self.pid = session.next_pending() or next(iter(session.state))
        self.edit: Optional[list] = None
        self.drag: Optional[int] = None
        self.row_mode = False
        self.corners: list = []
        self.view = (0, 0, 1.0)        # (x0, y0, échelle) de la vue centrale

        root.title(f"SmartParking V3 — revue géométrique — réviseur {session.reviewer}")
        root.configure(background="#101B2A")
        top = tk.Frame(root, background="#101B2A")
        top.pack(fill="x", padx=6, pady=4)
        tk.Label(top, text=f"Réviseur {session.reviewer}", fg="#F5F2EA", bg="#101B2A",
                 font=("Segoe UI", 11, "bold")).pack(side="left", padx=(0, 12))
        for text, cmd in (("◀ Place précédente", lambda: self.step(-1)), ("Place suivante ▶", lambda: self.step(1)),
                          ("Prochaine à revoir", self.next_pending), ("Annuler (Ctrl+Z)", self.undo)):
            ttk.Button(top, text=text, command=cmd).pack(side="left", padx=2)
        ttk.Label(top, text="   Image principale :").pack(side="left")
        self.img_var = tk.StringVar()
        labels = [self._img_label(i) for i in range(len(images))]
        self.img_box = ttk.Combobox(top, values=labels, state="readonly", width=28, textvariable=self.img_var)
        self.img_box.current(0)
        self.img_box.bind("<<ComboboxSelected>>", lambda e: self.set_main(self.img_box.current()))
        self.img_box.pack(side="left", padx=4)
        self.progress = tk.Label(top, fg="#A9B6C6", bg="#101B2A")
        self.progress.pack(side="right")

        body = tk.Frame(root, background="#101B2A")
        body.pack(fill="both", expand=True, padx=6)
        left = tk.Frame(body, background="#101B2A")
        left.pack(side="left", fill="y")
        self.group_var = tk.StringVar(value="Tous les groupes")
        gbox = ttk.Combobox(left, values=["Tous les groupes"] + list(ROW_GROUPS), state="readonly",
                            textvariable=self.group_var, width=26)
        gbox.bind("<<ComboboxSelected>>", lambda e: self.refresh_list())
        gbox.pack(fill="x")
        self.listbox = tk.Listbox(left, width=30, activestyle="none", bg="#202D3C", fg="#F5F2EA",
                                  selectbackground="#344457", font=("Consolas", 10), exportselection=False)
        self.listbox.pack(fill="y", expand=True, pady=4)
        self.listbox.bind("<<ListboxSelect>>", self.on_list)

        right = tk.Frame(body, background="#101B2A", width=430)
        right.pack(side="right", fill="y", padx=(6, 0))
        right.pack_propagate(False)
        self.overview = tk.Canvas(right, width=420, height=236, bg="#202D3C", highlightthickness=0)
        self.overview.pack()
        self.info = tk.Label(right, justify="left", anchor="w", fg="#F5F2EA", bg="#101B2A",
                             font=("Segoe UI", 10), wraplength=420)
        self.info.pack(fill="x", pady=(6, 2))
        self.alerts = tk.Label(right, justify="left", anchor="w", fg="#F5D623", bg="#101B2A",
                               font=("Segoe UI", 9), wraplength=420)
        self.alerts.pack(fill="x")
        src = tk.LabelFrame(right, text="Géométrie de travail", fg="#A9B6C6", bg="#101B2A")
        src.pack(fill="x", pady=4)
        ttk.Button(src, text="Afficher l'original", command=self.show_original).pack(side="left", padx=2, pady=2)
        self.btn_prop = ttk.Button(src, text="Afficher la proposition", command=self.show_proposal)
        self.btn_prop.pack(side="left", padx=2, pady=2)
        dec = tk.LabelFrame(right, text="Décision (une par place)", fg="#A9B6C6", bg="#101B2A")
        dec.pack(fill="x", pady=4)
        for i, (d, text) in enumerate((("conserver_original", "Conserver l'original"),
                                       ("adopter_proposition", "Adopter la proposition"),
                                       ("corriger", "Valider ma correction"), ("rejeter", "Rejeter"))):
            ttk.Button(dec, text=text, command=lambda d=d: self.decide(d)).grid(row=i // 2, column=i % 2,
                                                                               sticky="ew", padx=2, pady=2)
        dec.columnconfigure(0, weight=1)
        dec.columnconfigure(1, weight=1)
        tk.Label(right, text="Commentaire (obligatoire pour un rejet) :", fg="#A9B6C6", bg="#101B2A").pack(anchor="w")
        self.comment = ttk.Entry(right)
        self.comment.pack(fill="x")
        rowf = tk.LabelFrame(right, text="Mode rangée (P101–P224)", fg="#A9B6C6", bg="#101B2A")
        rowf.pack(fill="x", pady=6)
        self.btn_row = ttk.Button(rowf, text="Activer : cliquer 4 coins (HG, HD, BD, BG)", command=self.toggle_row)
        self.btn_row.grid(row=0, column=0, columnspan=4, sticky="ew", padx=2, pady=2)
        ttk.Label(rowf, text="1re place :").grid(row=1, column=0, sticky="w")
        self.first_var = tk.StringVar()
        self.first_box = ttk.Combobox(rowf, textvariable=self.first_var, width=7, state="readonly")
        self.first_box.grid(row=1, column=1, sticky="w")
        ttk.Label(rowf, text="Nombre :").grid(row=1, column=2, sticky="e")
        self.n_var = tk.StringVar()
        ttk.Entry(rowf, textvariable=self.n_var, width=5).grid(row=1, column=3, sticky="w")
        ttk.Button(rowf, text="Générer les polygones", command=self.generate_row).grid(
            row=2, column=0, columnspan=2, sticky="ew", padx=2, pady=2)
        ttk.Button(rowf, text="Effacer les coins", command=self.clear_corners).grid(
            row=2, column=2, columnspan=2, sticky="ew", padx=2, pady=2)
        self.legend = tk.Label(right, justify="left", anchor="w", fg="#A9B6C6", bg="#101B2A", font=("Segoe UI", 9),
                               wraplength=420,
                               text="Jaune : géométrie de travail (sommets déplaçables)\n"
                                    "Bleu pointillé : candidat d'origine\nOrange pointillé : proposition\n"
                                    "Vert fin : contours XML P001–P100 (repère)\nGris : autres places")
        self.legend.pack(fill="x", side="bottom")

        center = tk.Frame(body, background="#101B2A")
        center.pack(side="left", fill="both", expand=True, padx=6)
        self.canvas = tk.Canvas(center, bg="#101B2A", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.gallery = tk.Canvas(center, height=190, bg="#202D3C", highlightthickness=0)
        self.gallery.pack(fill="x", pady=(4, 6))
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.gallery.bind("<Button-1>", self.on_gallery)
        root.bind("<Control-z>", lambda e: self.undo())
        root.bind("<Prior>", lambda e: self.step(-1))
        root.bind("<Next>", lambda e: self.step(1))
        self.refresh_list()
        self.select(self.pid)

    # utilitaires
    def _img_label(self, i):
        r = self.meta[i]
        return f"{i + 1} · {r['date']} {int(r['heure']):02d}:{int(r['minute']):02d} · {r['meteo']}"

    def _photo(self, img):
        return _png_photo(self.tk, self.cv2, img)

    def ids(self):
        g = self.group_var.get()
        return list(self.s.state) if g not in ROW_GROUPS else group_ids(g)

    # liste
    def refresh_list(self):
        self.listbox.delete(0, "end")
        for i, pid in enumerate(self.ids()):
            st = self.s.state[pid]
            self.listbox.insert("end", f"{pid}  {STATUS_TEXT[st['decision']]}")
            col = "#F5F2EA" if st["decision"] is None else ("#808080" if st["decision"] == "rejeter" else "#36C995")
            self.listbox.itemconfig(i, fg=col)
        pr = self.s.progress()
        self.progress.configure(text=f"à revoir {pr['a_revoir']} / {pr['total']}   ·   rejetées {pr['rejeter']}")
        if self.pid in self.ids():
            k = self.ids().index(self.pid)
            self.listbox.selection_clear(0, "end")
            self.listbox.selection_set(k)
            self.listbox.see(k)

    def on_list(self, _):
        sel = self.listbox.curselection()
        if sel:
            self.select(self.ids()[sel[0]])

    def select(self, pid):
        self.pid, self.edit, self.drag = pid, None, None
        g = group_of(pid)
        self.first_box.configure(values=group_ids(g) if g in ROW_MODE_GROUPS else [])
        self.first_var.set("")
        self.refresh_list()
        self.redraw()

    def step(self, d):
        ids = self.ids()
        k = ids.index(self.pid) if self.pid in ids else 0
        self.select(ids[(k + d) % len(ids)])

    def next_pending(self):
        nxt = self.s.next_pending(self.pid)
        if nxt:
            self.group_var.set("Tous les groupes")
            self.select(nxt)

    def set_main(self, i):
        self.main_img = i
        self.img_box.current(i)
        self.redraw()

    # dessin
    def _crop_box(self):
        if self.row_mode:      # demi-rangée autour de la place sélectionnée (zoom suffisant pour cliquer)
            cx = centroid(self.s.points(self.pid))[0]
            pts = [p for q in group_ids(group_of(self.pid)) if abs(centroid(self.s.points(q))[0] - cx) <= 260
                   for p in self.s.points(q)] + list(self.corners)
            margin = 30
        else:
            pts = list(self.s.points(self.pid)) + list(self.s.candidates[self.pid])
            if self.pid in self.s.proposals:
                pts += list(self.s.proposals[self.pid])
            margin = 70
        a = np.asarray(pts, float)
        (x0, y0), (x1, y1) = a.min(axis=0) - margin, a.max(axis=0) + margin
        # élargir la fenêtre aux proportions de la vue centrale (l'image remplit la vue)
        cw, ch = max(self.canvas.winfo_width(), 200), max(self.canvas.winfo_height(), 200)
        w, h = x1 - x0, y1 - y0
        if w / h < cw / ch:
            w2 = min(W - 1, h * cw / ch)
            x0, x1 = (x0 + x1) / 2 - w2 / 2, (x0 + x1) / 2 + w2 / 2
        else:
            h2 = min(H - 1, w * ch / cw)
            y0, y1 = (y0 + y1) / 2 - h2 / 2, (y0 + y1) / 2 + h2 / 2
        dx = max(0, -x0) - max(0, x1 - (W - 1))
        dy = max(0, -y0) - max(0, y1 - (H - 1))
        x0, x1, y0, y1 = max(0, x0 + dx), min(W - 1, x1 + dx), max(0, y0 + dy), min(H - 1, y1 + dy)
        return int(x0), int(y0), int(x1), int(y1)

    def redraw(self):
        c = self.canvas
        cw, ch = max(c.winfo_width(), 200), max(c.winfo_height(), 200)
        x0, y0, x1, y1 = self._crop_box()
        sc = min(cw / (x1 - x0), ch / (y1 - y0))
        self.view = (x0, y0, sc)
        crop = self.cv2.resize(self.bgr[self.main_img][y0:y1, x0:x1], (int((x1 - x0) * sc), int((y1 - y0) * sc)),
                               interpolation=self.cv2.INTER_CUBIC)
        self.photo = self._photo(crop)
        c.delete("all")
        c.create_image(0, 0, image=self.photo, anchor="nw")
        tr = lambda pts: [v for x, y in pts for v in ((x - x0) * sc, (y - y0) * sc)]
        for p, pts in self.s.xml_polys.items():
            c.create_polygon(*tr(pts), outline="#36C995", fill="", width=1)
        for p, st in self.s.state.items():
            if p != self.pid:
                c.create_polygon(*tr(st["points"]), outline="#808080" if st["decision"] != "rejeter" else "#404040",
                                 fill="", width=1)
        c.create_polygon(*tr(self.s.candidates[self.pid]), outline="#70B7E8", fill="", width=2, dash=(4, 3))
        if self.pid in self.s.proposals:
            c.create_polygon(*tr(self.s.proposals[self.pid]), outline="#F5A623", fill="", width=2, dash=(6, 3))
        work = self.edit or list(self.s.points(self.pid))
        c.create_polygon(*tr(work), outline="#F5D623", fill="", width=3)
        for x, y in work:
            c.create_oval((x - x0) * sc - 6, (y - y0) * sc - 6, (x - x0) * sc + 6, (y - y0) * sc + 6,
                          fill="#F5D623", outline="#101B2A")
        cx, cy = centroid(work)
        c.create_text((cx - x0) * sc, (cy - y0) * sc, text=self.pid, fill="white", font=("Segoe UI", 11, "bold"))
        iw, ih = crop.shape[1], crop.shape[0]          # masquer les tracés hors de l'image
        for box in ((iw, 0, cw + 10, ch + 10), (0, ih, cw + 10, ch + 10)):
            c.create_rectangle(*box, fill="#101B2A", outline="")
        for k, (x, y) in enumerate(self.corners):
            c.create_oval((x - x0) * sc - 7, (y - y0) * sc - 7, (x - x0) * sc + 7, (y - y0) * sc + 7, fill="#F06B70")
            c.create_text((x - x0) * sc + 14, (y - y0) * sc - 12, text="HG HD BD BG".split()[k], fill="#F06B70",
                          font=("Segoe UI", 10, "bold"))
        if self.row_mode:
            c.create_rectangle(0, ch - 34, cw, ch, fill="#101B2A", outline="")
            c.create_text(10, ch - 17, anchor="w", fill="#F06B70", font=("Segoe UI", 11, "bold"),
                          text=f"MODE RANGÉE — {group_of(self.pid)} — cliquer les coins HG, HD, BD, BG "
                               f"({len(self.corners)}/4)")
        self.draw_overview()
        self.draw_gallery()
        self.draw_info()

    def draw_overview(self):
        o = self.overview
        sc = 420 / W
        img = self.cv2.resize(self.bgr[self.main_img], (420, int(H * sc)), interpolation=self.cv2.INTER_AREA)
        self.ov_photo = self._photo(img)
        o.delete("all")
        o.create_image(0, 0, image=self.ov_photo, anchor="nw")
        for p, st in self.s.state.items():
            col = "#F5D623" if p == self.pid else GEO_COLORS[st["decision"]]
            o.create_polygon(*[v * sc for xy in st["points"] for v in xy], outline=col, fill="",
                             width=2 if p == self.pid else 1)

    def draw_gallery(self):
        g = self.gallery
        g.delete("all")
        n = len(self.bgr)
        gw = max(g.winfo_width(), 400)
        tw = gw // n - 6
        x0, y0, x1, y1 = self._crop_box() if not self.row_mode else self._crop_box()
        sc = min(tw / (x1 - x0), 160 / (y1 - y0))
        self.g_photos = []
        work = self.edit or list(self.s.points(self.pid))
        for i, img in enumerate(self.bgr):
            crop = self.cv2.resize(img[y0:y1, x0:x1], (int((x1 - x0) * sc), int((y1 - y0) * sc)),
                                   interpolation=self.cv2.INTER_AREA)
            ph = self._photo(crop)
            self.g_photos.append(ph)
            gx = 3 + i * (tw + 6)
            g.create_image(gx, 2, image=ph, anchor="nw")
            g.create_polygon(*[v for x, y in work for v in (gx + (x - x0) * sc, 2 + (y - y0) * sc)],
                             outline="#F5D623", fill="", width=2)
            r = self.meta[i]
            g.create_text(gx, crop.shape[0] + 6, anchor="nw", fill="#F5F2EA" if i == self.main_img else "#A9B6C6",
                          font=("Segoe UI", 8), text=f"{int(r['heure']):02d}:{int(r['minute']):02d} {r['meteo']}")
        self.g_tile = tw + 6

    def draw_info(self):
        st = self.s.state[self.pid]
        prop = self.s.proposal_info.get(self.pid)
        lines = [f"{self.pid} — {group_of(self.pid)}",
                 f"Statut : {STATUS_TEXT[st['decision']]}   ·   géométrie de travail : {st['source']}"
                 + ("  (modifiée, non enregistrée)" if self.edit else "")]
        if st["commentaire"]:
            lines.append(f"Commentaire : {st['commentaire']}")
        if prop:
            lines.append(f"Proposition : {prop['statut']} (rangée XML {prop['rangee_xml']} {prop['cote']}, "
                         f"rang {prop['rang']}, résidu {prop['residu_rms_px']} px)"
                         + (f" — {prop['motif']}" if prop["motif"] else ""))
        self.info.configure(text="\n".join(lines))
        al = self.s.alerts(self.pid, self.edit) if self.edit else self.s.alerts(self.pid)
        self.alerts.configure(text="Alertes (informatives) :\n" + "\n".join(
            f"• {'BLOQUANT — ' if a.bloquant else ''}{a.message}" for a in al) if al else "Aucune alerte géométrique.")
        self.btn_prop.state(["!disabled"] if self.pid in self.s.proposals else ["disabled"])

    # interactions
    def _xy(self, e):
        x0, y0, sc = self.view
        return x0 + e.x / sc, y0 + e.y / sc

    def on_click(self, e):
        x, y = self._xy(e)
        if self.row_mode:
            if len(self.corners) < 4:
                self.corners.append((min(W - 1, max(0, x)), min(H - 1, max(0, y))))
            self.redraw()
            return
        sc = self.view[2]
        for k, (px, py) in enumerate(self.edit or self.s.points(self.pid)):
            if (px - x) ** 2 + (py - y) ** 2 <= (10 / sc) ** 2:
                self.edit = [list(p) for p in (self.edit or self.s.points(self.pid))]
                self.drag = k
                return

    def on_drag(self, e):
        if self.drag is None:
            return
        x, y = self._xy(e)
        self.edit[self.drag] = [min(W - 1, max(0, x)), min(H - 1, max(0, y))]
        self.redraw()

    def on_release(self, _):
        if self.drag is not None and self.edit is not None:
            self.s.set_points(self.pid, self.edit)
            self.edit, self.drag = None, None
            self.refresh_list()
            self.redraw()

    def on_gallery(self, e):
        i = int(e.x // max(self.g_tile, 1))
        if 0 <= i < len(self.bgr):
            self.img_box.current(i)
            self.set_main(i)

    def _guard(self, fn):
        from tkinter import messagebox
        try:
            fn()
        except ValueError as err:
            messagebox.showwarning("Action refusée", str(err))
        self.refresh_list()
        self.redraw()

    def show_original(self):
        self._guard(lambda: self.s.show_original(self.pid))

    def show_proposal(self):
        self._guard(lambda: self.s.show_proposal(self.pid))

    def undo(self):
        self._guard(lambda: self.s.undo(self.pid))

    def decide(self, d):
        def act():
            self.s.decide(self.pid, d, self.comment.get())
            self.comment.delete(0, "end")
        self._guard(act)

    def toggle_row(self):
        if group_of(self.pid) not in ROW_MODE_GROUPS:
            from tkinter import messagebox
            messagebox.showinfo("Mode rangée", "Sélectionner d'abord une place des rangées du haut (P101–P224).")
            return
        self.row_mode = not self.row_mode
        self.corners = []
        self.btn_row.configure(text="Quitter le mode rangée" if self.row_mode else
                               "Activer : cliquer 4 coins (HG, HD, BD, BG)")
        self.redraw()

    def clear_corners(self):
        self.corners = []
        self.redraw()

    def generate_row(self):
        def act():
            if not self.row_mode or len(self.corners) != 4:
                raise ValueError("Activer le mode rangée et cliquer les 4 coins (HG, HD, BD, BG)")
            if not self.first_var.get():
                raise ValueError("Choisir la première place de la rangée")
            try:
                n = int(self.n_var.get())
            except ValueError:
                raise ValueError("Saisir le nombre de places (entier)") from None
            self.s.apply_row(group_of(self.pid), self.first_var.get(), self.corners, n)
            self.row_mode, self.corners = False, []
            self.btn_row.configure(text="Activer : cliquer 4 coins (HG, HD, BD, BG)")
        self._guard(act)


def main(argv=None) -> int:  # pragma: no cover - lancement en ligne de commande
    ap = argparse.ArgumentParser(description="Revue géométrique V3 (aucune décision automatique)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("propositions", "figures", "reviser", "comparer", "valider"):
        p = sub.add_parser(name)
        p.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
        if name in ("figures", "reviser"):
            p.add_argument("--images-root", required=True, type=Path, help="Dossier des images originales PUCPR")
        if name == "reviser":
            p.add_argument("--reviseur", required=True)
            p.add_argument("--sortie", type=Path, default=None, help="Défaut : <annotations>/geometrie")
        if name == "figures":
            p.add_argument("--sortie", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "propositions":
        path, status = write_proposals(args.annotations)
        print(f"{path} : {status}")
    elif args.cmd == "figures":
        cand, xml, props = load_candidates(args.annotations), load_xml_polygons(args.annotations), \
            load_proposals(args.annotations)
        imgs = load_review_images(args.annotations)
        out_dir = args.sortie or Path(args.annotations) / "geometrie" / "figures"
        picks = [r for r in imgs if r["strate"] in ("presque_vide", "charge_midi", "charge_soir")]
        for r in picks:
            img = read_bgr(find_image(args.images_root, r["image"]))
            print(proposals_figure([(f"{r['image']} ({r['strate']})", img)], cand, props, xml,
                                   out_dir / f"propositions_{r['strate']}_{r['image']}.jpg"))
    elif args.cmd == "reviser":
        out_root = args.sortie or Path(args.annotations) / "geometrie"
        session = ReviewSession(args.reviseur, load_candidates(args.annotations), load_proposals(args.annotations),
                                load_xml_polygons(args.annotations), out_root)
        import tkinter as tk
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
        root = tk.Tk()
        root.geometry(f"{min(root.winfo_screenwidth() - 40, 1880)}x{min(root.winfo_screenheight() - 90, 1000)}+10+10")
        try:
            root.state("zoomed")
        except tk.TclError:
            pass
        ReviewApp(root, session, load_review_images(args.annotations), args.images_root)
        root.mainloop()
    elif args.cmd == "comparer":
        path, arb, missing = write_comparison(args.annotations)
        print(f"{path}\n{arb}" + (f"\nDésaccords absents de l'arbitrage existant : {missing}" if missing else ""))
    else:
        path, status = write_validated(args.annotations)
        print(f"{path} : {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
