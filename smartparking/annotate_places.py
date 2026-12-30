"""Outil d'annotation V3 (pilote) : états 0 / 1 / -1 des places.

La géométrie n'est PLUS revue ici : seules les places P101+ validées après la double revue
géométrique et l'arbitrage (annotations/v3/geometrie/places_validees_1280.json, produit par
smartparking.revue_geometrie valider) sont chargées ; les places rejetées ou non arbitrées sont exclues.

Principes (voir annotations/v3/GUIDE_ANNOTATEURS.md) :
- l'image originale 1280×720 est affichée telle quelle (zoom réglable, coordonnées
  toujours enregistrées en pixels originaux) ;
- aucune place n'est préremplie : l'état initial est « non annoté » ;
- aucune prédiction de modèle n'est calculée ni affichée, aucun état XML n'est lu :
  les 10 places de contrôle P001–P100 ne sont connues que par leur géométrie ;
- chaque annotateur écrit uniquement ses propres fichiers, sauvegardés à chaque action.

Usage :
    python -m smartparking.annotate_places --annotateur A --images-root <dossier PUCPR>
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATIONS = ROOT / "annotations" / "v3"
LABELS = (0, 1, -1)
LABEL_NAMES = {0: "libre", 1: "occupée", -1: "incertain"}
DECISIONS = ("valide", "a_corriger", "rejeter")
_ANNOTATOR = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


@dataclass(frozen=True)
class Place:
    id: str
    points: tuple                 # sommets (x, y) en pixels 1280×720
    kind: str                     # "candidate" (P101+) ou "controle" (P001–P100)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_csv(path: Path, fields: Sequence[str], rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fields))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _parse_points(text: str) -> tuple:
    return tuple(tuple(int(v) for v in p.split()) for p in text.split(";"))


def _format_points(points) -> str:
    return ";".join(f"{int(x)} {int(y)}" for x, y in points)


# --------------------------------------------------------------------------- entrées
VALIDATED_GEOMETRY = Path("geometrie") / "places_validees_1280.json"


def load_inputs(annotations: Path = DEFAULT_ANNOTATIONS):
    """(images pilote, places P101+ VALIDÉES, places de contrôle par image) — géométrie seulement."""
    annotations = Path(annotations)
    images = [r["image"] for r in _read_csv(annotations / "pilote" / "selection_pilote.csv")]
    validated = annotations / VALIDATED_GEOMETRY
    if not validated.exists():
        raise ValueError("Géométrie P101+ non validée : terminer la revue A/B et l'arbitrage, puis lancer "
                         "« python -m smartparking.revue_geometrie valider »")
    geo = json.loads(validated.read_text(encoding="utf-8"))
    if geo.get("statut") != "valide_apres_double_revue":
        raise ValueError(f"{validated.name} : statut inattendu {geo.get('statut')!r}")
    candidates = [Place(r["id"], tuple(tuple(p) for p in r["points"]), "candidate") for r in geo["places"]]
    corr = {r["place_id"]: _parse_points(r["xml_points_1280"])
            for r in _read_csv(annotations / "correspondance_p001_p100_xml.csv")}
    controls: dict[str, list[Place]] = {im: [] for im in images}
    for r in _read_csv(annotations / "pilote" / "controle_aveugle_tirage.csv"):
        if r["image"] in controls:
            controls[r["image"]].append(Place(r["place_id"], corr[r["place_id"]], "controle"))
    if not images or not candidates:
        raise ValueError("Fichiers du pilote incomplets : lancer d'abord smartparking.pklot_raw construire")
    return images, candidates, controls


# --------------------------------------------------------------------------- session
class AnnotationSession:
    """État d'annotation d'UN annotateur, sauvegardé à chaque modification."""

    def __init__(self, annotator: str, images: Sequence[str], candidates: Sequence[Place],
                 controls: dict[str, Sequence[Place]], out_dir: Path,
                 clock: Callable[[], float] = time.monotonic):
        if not _ANNOTATOR.match(annotator or ""):
            raise ValueError("Identifiant d'annotateur requis (lettres, chiffres, - ou _)")
        self.annotator = annotator
        self.images = list(images)
        self.candidates = list(candidates)
        self.controls = {im: list(controls.get(im, [])) for im in self.images}
        self.out_dir = Path(out_dir)
        self.clock = clock
        self.labels: dict[tuple[str, str], int] = {}
        self.done: set[str] = set()
        self.seconds: dict[str, float] = {im: 0.0 for im in self.images}
        self.geometry: dict[str, dict] = {}
        self._timer: Optional[tuple[str, float]] = None
        self._load()

    # fichiers
    @property
    def labels_path(self) -> Path:
        return self.out_dir / f"etats_{self.annotator}.csv"

    @property
    def times_path(self) -> Path:
        return self.out_dir / f"temps_{self.annotator}.csv"

    @property
    def geometry_path(self) -> Path:
        return self.out_dir / f"geometrie_{self.annotator}.csv"

    def _load(self) -> None:
        kinds = {(im, p.id) for im in self.images for p in self.places_for(im)}
        for r in _read_csv(self.labels_path):
            key = (r["image"], r["place_id"])
            if key in kinds and int(r["label"]) in LABELS:
                self.labels[key] = int(r["label"])
        for r in _read_csv(self.times_path):
            if r["image"] in self.seconds:
                self.seconds[r["image"]] = float(r["duree_s"])
                if r["termine"] == "1":
                    self.done.add(r["image"])
        for r in _read_csv(self.geometry_path):
            self.geometry[r["place_id"]] = dict(decision=r["decision"], points=_parse_points(r["points_corriges"]),
                                                commentaire=r["commentaire"])

    def _save_labels(self) -> None:
        kind = {(im, p.id): p.kind for im in self.images for p in self.places_for(im)}
        rows = [dict(image=im, place_id=pid, type=kind[(im, pid)], label=v,
                     annotateur=self.annotator, horodatage=_now())
                for (im, pid), v in sorted(self.labels.items())]
        _atomic_csv(self.labels_path, ("image", "place_id", "type", "label", "annotateur", "horodatage"), rows)

    def _save_times(self) -> None:
        rows = [dict(image=im, duree_s=round(self.seconds[im], 1), termine=int(im in self.done),
                     annotateur=self.annotator, derniere_maj=_now()) for im in self.images]
        _atomic_csv(self.times_path, ("image", "duree_s", "termine", "annotateur", "derniere_maj"), rows)

    def _save_geometry(self) -> None:
        orig = {p.id: p.points for p in self.candidates}
        rows = [dict(place_id=pid, decision=g["decision"], points_origine=_format_points(orig[pid]),
                     points_corriges=_format_points(g["points"]), commentaire=g["commentaire"],
                     annotateur=self.annotator, horodatage=_now()) for pid, g in sorted(self.geometry.items())]
        _atomic_csv(self.geometry_path, ("place_id", "decision", "points_origine", "points_corriges",
                                         "commentaire", "annotateur", "horodatage"), rows)

    # places et états
    def places_for(self, image: str) -> list[Place]:
        if image not in self.controls:
            raise KeyError(f"Image hors pilote : {image}")
        return self.candidates + self.controls[image]

    def label(self, image: str, place_id: str) -> Optional[int]:
        return self.labels.get((image, place_id))

    def set_label(self, image: str, place_id: str, value: Optional[int]) -> None:
        if place_id not in {p.id for p in self.places_for(image)}:
            raise KeyError(f"Place inconnue pour cette image : {place_id}")
        if value is not None and (isinstance(value, bool) or value not in LABELS):
            raise ValueError("État autorisé : 0, 1 ou -1")
        if value is None:
            self.labels.pop((image, place_id), None)
            if image in self.done:          # une image effacée n'est plus terminée
                self.done.discard(image)
                self._save_times()
        else:
            self.labels[(image, place_id)] = value
        self._save_labels()

    def cycle(self, image: str, place_id: str) -> int:
        """Non annoté -> 0 -> 1 -> -1 -> 0 ..."""
        cur = self.label(image, place_id)
        nxt = {None: 0, 0: 1, 1: -1, -1: 0}[cur]
        self.set_label(image, place_id, nxt)
        return nxt

    def missing(self, image: str) -> list[str]:
        return [p.id for p in self.places_for(image) if self.label(image, p.id) is None]

    def is_complete(self, image: str) -> bool:
        return not self.missing(image)

    def mark_done(self, image: str) -> None:
        if not self.is_complete(image):
            raise ValueError(f"{len(self.missing(image))} place(s) non annotée(s)")
        self.done.add(image)
        self._save_times()

    def progress(self) -> dict:
        total = sum(len(self.places_for(im)) for im in self.images)
        return dict(annotees=len(self.labels), total=total, images_terminees=len(self.done),
                    images=len(self.images))

    # chronomètre
    def start_timer(self, image: str) -> None:
        self.stop_timer()
        self.places_for(image)
        self._timer = (image, self.clock())

    def stop_timer(self) -> None:
        if self._timer is not None:
            image, t0 = self._timer
            self.seconds[image] += max(0.0, self.clock() - t0)
            self._timer = None
            self._save_times()

    # géométrie
    def set_decision(self, place_id: str, decision: str, points=None, commentaire: str = "") -> None:
        orig = {p.id: p.points for p in self.candidates}
        if place_id not in orig:
            raise KeyError("Revue de géométrie : places candidates P101+ seulement")
        if decision not in DECISIONS:
            raise ValueError(f"Décision autorisée : {DECISIONS}")
        pts = tuple(tuple(int(v) for v in p) for p in (points if points is not None else orig[place_id]))
        if len(pts) != 4 or any(not (0 <= x < 1280 and 0 <= y < 720) for x, y in pts):
            raise ValueError("Quatre sommets dans l'image 1280×720 attendus")
        if decision != "a_corriger" and pts != orig[place_id]:
            raise ValueError("Des sommets déplacés impliquent la décision « a_corriger »")
        self.geometry[place_id] = dict(decision=decision, points=pts, commentaire=commentaire)
        self._save_geometry()

    def current_points(self, place_id: str) -> tuple:
        g = self.geometry.get(place_id)
        return g["points"] if g else {p.id: p.points for p in self.candidates}[place_id]


# --------------------------------------------------------------------------- géométrie utilitaire
def point_in_polygon(x: float, y: float, poly) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def place_at(x: float, y: float, places: Sequence[Place], points_of=lambda p: p.points) -> Optional[Place]:
    hits = [p for p in places if point_in_polygon(x, y, points_of(p))]
    if not hits:
        return None
    def d2(p):
        pts = points_of(p)
        cx = sum(a for a, _ in pts) / len(pts)
        cy = sum(b for _, b in pts) / len(pts)
        return (cx - x) ** 2 + (cy - y) ** 2
    return min(hits, key=d2)


def find_image(images_root: Path, stem: str) -> Path:
    hits = sorted(Path(images_root).rglob(f"{stem}.jpg"))
    if len(hits) != 1:
        raise FileNotFoundError(f"Image originale introuvable ou ambiguë : {stem}")
    return hits[0]


# --------------------------------------------------------------------------- interface Tkinter
COLORS = {None: "#2FD0FF", 0: "#36C995", 1: "#F06B70", -1: "#F5A623"}   # cyan = non annotée
GEO_COLORS = {None: "#70B7E8", "valide": "#36C995", "a_corriger": "#F5D623", "rejeter": "#606060"}


class AnnotationApp:  # pragma: no cover - interface graphique, testée à la main
    def __init__(self, root, session: AnnotationSession, images_root: Path, zoom: float = 1.0):
        import tkinter as tk
        import cv2
        import numpy as np

        self.tk, self.cv2, self.np = tk, cv2, np
        self.root, self.s, self.images_root, self.zoom = root, session, Path(images_root), zoom
        self.mode = tk.StringVar(value="etats")
        self.index = 0
        self.selected: Optional[str] = None
        self.drag: Optional[tuple[str, int]] = None
        root.title(f"SmartParking V3 — annotation pilote — annotateur {session.annotator}")
        bar = tk.Frame(root)
        bar.pack(fill="x")
        tk.Button(bar, text="< Précédente", command=lambda: self.go(-1)).pack(side="left", padx=6)
        tk.Button(bar, text="Suivante >", command=lambda: self.go(1)).pack(side="left")
        tk.Button(bar, text="Image terminée", command=self.finish).pack(side="left", padx=6)
        tk.Button(bar, text="Zoom +", command=lambda: self.set_zoom(1.25)).pack(side="right")
        tk.Button(bar, text="Zoom -", command=lambda: self.set_zoom(0.8)).pack(side="right")
        self.status = tk.Label(root, anchor="w")
        self.status.pack(fill="x")
        frame = tk.Frame(root)
        frame.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(frame, background="#101B2A", highlightthickness=0)
        xs = tk.Scrollbar(frame, orient="horizontal", command=self.canvas.xview)
        ys = tk.Scrollbar(frame, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=xs.set, yscrollcommand=ys.set)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        for key, val in (("0", 0), ("1", 1), ("u", -1), ("U", -1)):
            root.bind(key, lambda e, v=val: self.key_label(v))
        root.bind("<Delete>", lambda e: self.key_label(None))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.load_image()

    # image
    def load_image(self):
        stem = self.s.images[self.index]
        data = Path(find_image(self.images_root, stem)).read_bytes()
        self.bgr = self.cv2.imdecode(self.np.frombuffer(data, self.np.uint8), self.cv2.IMREAD_COLOR)
        if self.bgr is None or self.bgr.shape[:2] != (720, 1280):
            raise ValueError(f"Image originale 1280×720 attendue : {stem}")
        self.s.start_timer(stem)
        self.selected = None
        self.redraw()

    def set_zoom(self, factor):
        self.zoom = min(3.0, max(0.4, self.zoom * factor))
        self.redraw()

    def redraw(self):
        stem = self.s.images[self.index]
        h, w = self.bgr.shape[:2]
        img = self.cv2.resize(self.bgr, (int(w * self.zoom), int(h * self.zoom)), interpolation=self.cv2.INTER_LINEAR)
        ok, png = self.cv2.imencode(".png", img)
        self.photo = self.tk.PhotoImage(data=base64.b64encode(png.tobytes()).decode("ascii"))
        c = self.canvas
        c.delete("all")
        c.create_image(0, 0, image=self.photo, anchor="nw")
        c.configure(scrollregion=(0, 0, img.shape[1], img.shape[0]))
        geo = self.mode.get() == "geometrie"
        places = self.s.candidates if geo else self.s.places_for(stem)
        for p in places:
            pts = self.s.current_points(p.id) if p.kind == "candidate" else p.points
            flat = [v * self.zoom for xy in pts for v in xy]
            if geo:
                g = self.s.geometry.get(p.id)
                color = GEO_COLORS[g["decision"] if g else None]
            else:
                color = COLORS[self.s.label(stem, p.id)]
            width = 3 if p.id == self.selected else (2 if not geo and self.s.label(stem, p.id) is None else 1)
            dash = (3, 2) if (not geo and self.s.label(stem, p.id) is None) else None
            c.create_polygon(*flat, outline=color, fill="", width=width, dash=dash)
            cx = sum(pts[i][0] for i in range(4)) / 4 * self.zoom
            cy = sum(pts[i][1] for i in range(4)) / 4 * self.zoom
            c.create_text(cx, cy, text=p.id[1:], fill="white", font=("Segoe UI", max(6, int(7 * self.zoom))))
            if geo and p.id == self.selected:
                for x, y in pts:
                    c.create_oval(x * self.zoom - 3, y * self.zoom - 3, x * self.zoom + 3, y * self.zoom + 3,
                                  fill="#F5D623", outline="")
        pr = self.s.progress()
        miss = len(self.s.missing(stem))
        self.status.configure(text=(
            f"Image {self.index + 1}/{len(self.s.images)} : {stem}   |   reste à annoter : {miss}   |   "
            f"terminées : {pr['images_terminees']}/{pr['images']}   |   "
            f"{'TERMINÉE' if stem in self.s.done else 'en cours'}   |   sélection : {self.selected or '—'}   |   "
            "clic = cycle 0→1→-1, touches 0 / 1 / U, Suppr = effacer"))

    # navigation
    def go(self, step):
        self.s.stop_timer()
        self.index = (self.index + step) % len(self.s.images)
        self.load_image()

    def finish(self):
        from tkinter import messagebox
        stem = self.s.images[self.index]
        try:
            self.s.mark_done(stem)
        except ValueError as e:
            messagebox.showwarning("Image incomplète", str(e))
        self.redraw()

    def close(self):
        self.s.stop_timer()
        self.root.destroy()

    # interactions
    def _xy(self, event):
        return self.canvas.canvasx(event.x) / self.zoom, self.canvas.canvasy(event.y) / self.zoom

    def on_click(self, event):
        x, y = self._xy(event)
        stem = self.s.images[self.index]
        if self.mode.get() == "geometrie":
            if self.selected:
                pts = self.s.current_points(self.selected)
                for k, (px, py) in enumerate(pts):
                    if (px - x) ** 2 + (py - y) ** 2 <= (8 / self.zoom) ** 2:
                        self.drag = (self.selected, k)
                        return
            hit = place_at(x, y, self.s.candidates, lambda p: self.s.current_points(p.id))
            self.selected = hit.id if hit else None
        else:
            hit = place_at(x, y, self.s.places_for(stem))
            self.selected = hit.id if hit else None
            if hit:
                self.s.cycle(stem, hit.id)
        self.redraw()

    def on_drag(self, event):
        if not self.drag:
            return
        pid, k = self.drag
        x, y = self._xy(event)
        pts = [list(p) for p in self.s.current_points(pid)]
        pts[k] = [int(min(1279, max(0, round(x)))), int(min(719, max(0, round(y))))]
        g = self.s.geometry.get(pid, {})
        self.s.set_decision(pid, "a_corriger", pts, g.get("commentaire", ""))
        self.redraw()

    def on_release(self, event):
        self.drag = None

    def key_label(self, value):
        if self.mode.get() != "etats" or not self.selected:
            return
        self.s.set_label(self.s.images[self.index], self.selected, value)
        self.redraw()

    def decide(self, decision):
        if self.mode.get() != "geometrie" or not self.selected:
            return
        pid = self.selected
        orig = {p.id: p.points for p in self.s.candidates}[pid]
        pts = self.s.current_points(pid) if decision == "a_corriger" else orig
        self.s.set_decision(pid, decision, pts, self.comment.get().strip())
        self.comment.delete(0, "end")
        self.redraw()


def main(argv=None) -> int:  # pragma: no cover - lancement interactif
    ap = argparse.ArgumentParser(description="Annotation V3 (pilote) — aucune prédiction, aucun préremplissage")
    ap.add_argument("--annotateur", required=True)
    ap.add_argument("--images-root", required=True, type=Path, help="Dossier des images originales PUCPR 1280×720")
    ap.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    ap.add_argument("--sortie", type=Path, default=None, help="Défaut : <annotations>/pilote/labels")
    ap.add_argument("--zoom", type=float, default=1.0)
    args = ap.parse_args(argv)
    images, candidates, controls = load_inputs(args.annotations)
    out = args.sortie or Path(args.annotations) / "pilote" / "labels"
    session = AnnotationSession(args.annotateur, images, candidates, controls, out)
    import tkinter as tk
    root = tk.Tk()
    root.geometry("1300x820")
    AnnotationApp(root, session, args.images_root, args.zoom)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
