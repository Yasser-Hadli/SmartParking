"""Application SmartParking : page d'accueil + analyse V3 (256 régions), vue V1 (100 places) et comparaison V1 / V3.

Lancement : double-clic sur SmartParking.bat, ou
    .\\.venv\\Scripts\\python.exe -m smartparking.app_smartparking

L'interface n'invente rien : tous les nombres affichés viennent de pipeline_v3.analyse() (V3), du véritable
pipeline V1 (demo_predict.classify_frame, via smartparking.v1_vue) et des model_info.json gelés. Une image
refusée (format, qualité, cadrage) n'affiche AUCUNE prédiction de la version qui l'a refusée.
"""
from __future__ import annotations

import json
import logging
import queue
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from smartparking import pipeline_v3 as P
from smartparking import hybride_v3 as H
from smartparking import pipeline_ufpr04 as U
from smartparking import v1_vue as V1
from smartparking.app_demo import COL, bgr_to_png_b64, display_name, fit_size, fr_number, read_image

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "demo_images" / "v3"
DEMO_UFPR04 = ROOT / "demo_images" / "ufpr04"
ARTIFACTS = ROOT / "artifacts"
SUFFIXES = (".jpg", ".jpeg", ".png")
log = logging.getLogger("smartparking.app")

COL = dict(COL, uncertain="#F2B84B", unreliable="#7C8796")
ETAT_COL = dict(libre="free", occupee="occupied", incertaine="uncertain", non_fiable="unreliable")
ETAT_FR = dict(libre="LIBRE (0)", occupee="OCCUPÉE (1)", incertaine="INCERTAINE", non_fiable="NON ANALYSÉE")
FIAB_FR = dict(verifiee="Géométrie vérifiée (XML officiel PKLot)",
               estimee="Géométrie estimée (contrôle automatique réussi)",
               non_fiable="Géométrie non fiable (non analysée)")
ETAPE_FR = dict(format="IMAGE REFUSÉE — FORMAT", qualite="IMAGE REFUSÉE — QUALITÉ INSUFFISANTE",
                cadrage="IMAGE REFUSÉE — CADRAGE DIFFÉRENT")


# ============================================================== fonctions sans interface (testées)
def list_demo_images(directory: Path = DEMO_DIR) -> list[tuple[Path, str]]:
    """(chemin, libellé) des images de démonstration ; libellés lus dans demo.json s'il existe."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    labels = {}
    meta = directory / "demo.json"
    if meta.exists():
        labels = {d["fichier"]: d["libelle"] for d in json.loads(meta.read_text(encoding="utf-8"))["images"]}
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
    return [(p, labels.get(p.name, display_name(p))) for p in files]


def load_engine():
    """(modèle, None) ou (None, message d'erreur lisible)."""
    try:
        return P.load_model(), None
    except FileNotFoundError as exc:
        return None, f"Fichier manquant : {Path(exc.filename).name if exc.filename else exc}"
    except Exception as exc:  # message clair pour le jury, détail dans la console
        log.exception("Chargement du modèle V3 impossible")
        return None, str(exc)


def pct(v) -> str:
    return "—" if v is None else f"{fr_number(100 * v, 1)} %"


EVALUATION_TEST = ROOT / "docs" / "figures" / "v3" / "evaluation_test.json"


def test_final_v3(info: dict, path: Path = EVALUATION_TEST) -> str:
    """Résultat Test à afficher, lu (sans rien écrire) dans le rapport de l'évaluation finale unique.

    model_info.json reste gelé : son champ « test » date d'avant l'évaluation. Le résultat n'est affiché
    que si l'évaluation porte bien sur ce modèle et cette configuration (mêmes empreintes SHA-256)."""
    try:
        r = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "non encore évalué"
    except (OSError, ValueError):
        return "rapport d'évaluation illisible"
    emp = r.get("empreintes_avant", {})
    if (emp.get("models/v3/svm_pipeline.joblib") != info.get("pipeline_sha256")
            or emp.get("configs/parking_v3_256.json") != info.get("configuration_sha256")):
        return "non disponible pour ce modèle (empreintes différentes)"
    m, d = r["principal"]["V3"], r["donnees"]
    return (f"exactitude {fr_number(100 * m['accuracy'], 2)} % sur P001–P100 "
            f"({fr_number(d['images_test'], 0)} images, évaluation unique)")


def summary(result: P.Analyse) -> dict:
    """Valeurs affichées dans les cartes ; '—' si l'image est refusée (aucune prédiction)."""
    if result.statut != "analysee":
        return dict(libres="—", occupees="—", incertaines="—", non_fiables="—", taux="—", taux_valeur=None,
                    temps=f"{fr_number(result.temps_ms.get('total', 0) / 1000, 2)} s")
    b = result.bilan()
    t = b["toutes"]
    return dict(libres=str(t["libre"]), occupees=str(t["occupee"]), incertaines=str(t["incertaine"]),
                non_fiables=str(b["non_fiables"]), taux=pct(t["taux_occupation"]), taux_valeur=t["taux_occupation"],
                temps=f"{fr_number(result.temps_ms['total'] / 1000, 2)} s",
                verifiees=b["verifiees"], estimees=b["estimees"])


def place_lines(p: P.PlaceResult, info: dict) -> list[tuple[str, str]]:
    inc = info["incertitude"]
    lines = [("Place", p.id), ("Géométrie", FIAB_FR[p.fiabilite]), ("État", ETAT_FR[p.etat])]
    if p.score is not None:
        d = p.score - inc["seuil"]
        lines.append(("Score SVM", f"{p.score:+.3f}  (seuil {inc['seuil']:+.2f}, marge ±{inc['marge']:.2f})"))
        lines.append(("Confiance", "faible (dans la marge)" if abs(d) < inc["marge"] else
                      ("élevée" if abs(d) >= 2 * inc["marge"] + 0.5 else "moyenne")))
    if p.signal_fond is not None:
        lines.append(("Écart au parking vide", f"{p.signal_fond:.3f}  (seuil {inc['seuil_signal_fond']:.3f})"))
    if p.motif:
        lines.append(("Remarque", p.motif))
    return lines


def detail_text(p: P.PlaceResult, info: dict) -> str:
    """Texte du panneau « Détail d'une place » (une région non analysée garde son motif)."""
    order = ("Place", "État", "Score SVM", "Confiance", "Écart au parking vide", "Géométrie", "Remarque")
    lines = sorted(place_lines(p, info), key=lambda ab: order.index(ab[0]) if ab[0] in order else len(order))
    return "\n".join(f"{a} : {b}" for a, b in lines)   # l'essentiel d'abord : visible même si le panneau est court


def pick_place(result: P.Analyse, x: float, y: float) -> P.PlaceResult | None:
    """Place sous le pointeur (coordonnées image 1280×720).

    Une région non analysée peut recouvrir une place analysée (doublon géométrique, ex. P245 sur P048) :
    la place analysée est alors choisie ; la région non analysée reste accessible là où elle est seule."""
    hits = [p for p in result.places
            if cv2.pointPolygonTest(np.float32(p.polygon), (float(x), float(y)), False) >= 0]
    pool = [p for p in hits if p.etat != "non_fiable"] or hits
    if not pool:
        return None
    return min(pool, key=lambda p: float(np.linalg.norm(p.polygon.mean(0) - [x, y])))


def to_canvas(view: tuple[float, float, float], x: float, y: float) -> tuple[float, float]:
    """Image 1280×720 -> canevas ; view = (échelle image/affichage, décalage x, décalage y)."""
    k, ox, oy = view
    return x / k + ox, y / k + oy


def label_anchor(polygon, view: tuple[float, float, float]) -> tuple[float, float]:
    """Point du canevas centré au-dessus de la place, où poser son numéro agrandi."""
    poly = np.asarray(polygon, float)
    return to_canvas(view, float(poly[:, 0].mean()), float(poly[:, 1].min()))


def _write_outputs(png_path: Path, image: np.ndarray, payload: dict) -> Path:
    png_path = Path(png_path)
    for protected in ("data", "demo_images", "models", "configs", "annotations"):
        if (ROOT / protected) in png_path.resolve().parents:
            raise ValueError(f"Enregistrement refusé dans le dossier protégé « {protected} ».")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Encodage PNG impossible.")
    png_path.write_bytes(buf.tobytes())
    js = png_path.with_suffix(".json")
    js.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    return js


def save_result(result: P.Analyse, png_path: Path, source: str | None) -> Path:
    return _write_outputs(png_path, P.render(result, show_ids=True), P.report(result, source))


# ============================================================== versions V1 / V3 (fonctions testées)
MODES = ("v3", "ufpr04", "hybride", "v1", "compare")
MODE_LABEL = dict(ufpr04="UFPR04 · 28 PLACES", v3="V3 · 256 RÉGIONS", hybride="V3 HYBRIDE", v1="V1 · 100 PLACES", compare="COMPARER V1 / V3")
MODE_NOTE = dict(
    ufpr04="Caméra UFPR04 : 28 places annotées au centre. Les zones hors contours ne sont pas surveillées.",
    v3="Version finale : 256 régions (places vérifiées, estimées et non analysées), classe « incertaine ».",
    hybride="Expérimental : SVM V3 et détecteur auxiliaire ; les désaccords sont incertains, pas des erreurs prouvées.",
    v1="Version initiale de l'équipe : 100 places P001–P100, rectangles, deux états seulement (pas d'incertaine).",
    compare="Même image, deux pipelines réels. Un désaccord V1/V3 n'est pas une erreur : aucune annotation n'est lue.")


def versions_for(mode: str) -> tuple[str, ...]:
    """Pipelines à exécuter pour un mode d'affichage."""
    return {"ufpr04": ("ufpr04",), "v3": ("v3",), "hybride": ("hybride",), "v1": ("v1",), "compare": ("v1", "v3")}[mode]


def mode_available(mode: str, has_v3: bool, has_v1: bool) -> bool:
    """Un mode n'est proposé que si tous ses pipelines sont chargés : V3 ne dépend jamais de V1."""
    have = dict(ufpr04=has_v3, v3=has_v3, hybride=has_v3, v1=has_v1)
    return all(have[v] for v in versions_for(mode))


def summary_v1(r: V1.AnalyseV1) -> dict:
    """Cartes du mode V1 : V1 n'a ni classe incertaine ni région non analysée (« — », non prévu)."""
    temps = f"{fr_number(r.temps_ms.get('total', 0) / 1000, 2)} s"
    if r.statut != "analysee":
        return dict(libres="—", occupees="—", incertaines="—", non_fiables="—", taux="—", taux_valeur=None,
                    temps=temps)
    c = r.compte()
    return dict(libres=str(c["libre"]), occupees=str(c["occupee"]), incertaines="—", non_fiables="—",
                taux=pct(c["taux_occupation"]), taux_valeur=c["taux_occupation"], temps=temps, total=c["total"])


def detail_text_v1(p: V1.PlaceV1) -> str:
    x1, y1, x2, y2 = p.bbox_640
    return "\n".join((f"Place : {p.id}", "Version : V1 (version initiale)", f"État : {ETAT_FR[p.etat]}",
                      "Score SVM : non fourni (V1 ne renvoie que la décision 0 / 1)",
                      f"Zone découpée : rectangle ({x1}, {y1})–({x2}, {y2}) de l'image réduite en 640×640, "
                      "redimensionné en 96×96",
                      "Remarque : pas de classe incertaine en V1"))


def _cadrage_v1(r: V1.AnalyseV1) -> str:
    if r.statut != "analysee":
        return f"refusé ({r.message})"
    if r.diagnostic:
        return f"refusé ({r.cadrage.get('raison', '')}), contourné : diagnostic"
    return f"accepté (dérive {fr_number(r.cadrage.get('max_corner_shift_px', 0), 2)} px, sans recalage)"


def _cadrage_v3(r: P.Analyse) -> str:
    if r.statut != "analysee":
        return f"refusé — {r.etape_refus} ({r.message})"
    if r.diagnostic:
        return f"refusé ({r.cadrage.get('raison', '')}), contourné : diagnostic"
    return f"accepté et recalé (dérive corrigée {fr_number(r.cadrage.get('max_corner_shift_px', 0), 2)} px)"


def statut_court(r, recale: bool = False) -> str:
    """Verdict de cadrage en un ou deux mots (le détail et la raison sont dans le bandeau)."""
    if r.statut != "analysee":
        return "REFUSÉE"
    if r.diagnostic:
        return "refusée, contournée"
    return "acceptée et recalée" if recale else "acceptée"


def compare_rows(r1: V1.AnalyseV1 | None, r3: P.Analyse | None) -> list[tuple[str, str, str]]:
    """Tableau côte à côte (libellé, V1, V3). Les compteurs ne sont PAS des mesures de performance."""
    def counts1(key):
        return "—" if r1 is None or r1.statut != "analysee" else str(r1.compte()[key])

    def counts3(key, fiab=("verifiee", "estimee")):
        return "—" if r3 is None or r3.statut != "analysee" else str(r3.compte(fiab)[key])
    ok1 = r1 is not None and r1.statut == "analysee"
    ok3 = r3 is not None and r3.statut == "analysee"
    return [
        ("Périmètre", "100 places (P001–P100)", "256 régions"),
        ("Cadrage", "—" if r1 is None else statut_court(r1), "—" if r3 is None else statut_court(r3, recale=True)),
        ("Libres", counts1("libre"), counts3("libre")),
        ("Occupées", counts1("occupee"), counts3("occupee")),
        ("Incertaines", "non prévu", counts3("incertaine")),
        ("Non analysées", "non prévu", "—" if not ok3 else str(sum(p.etat == "non_fiable" for p in r3.places))),
        ("Occupées sur P001–P100", counts1("occupee"), counts3("occupee", ("verifiee",))),
        ("Taux d'occupation", pct(r1.compte()["taux_occupation"]) if ok1 else "—",
         pct(r3.compte()["taux_occupation"]) if ok3 else "—"),
        ("Temps d'analyse", "—" if r1 is None else f"{fr_number(r1.temps_ms.get('total', 0) / 1000, 2)} s",
         "—" if r3 is None else f"{fr_number(r3.temps_ms.get('total', 0) / 1000, 2)} s"),
    ]


def compare_text(cmp: dict) -> str:
    """Phrase sur les désaccords V1/V3 : jamais présentés comme des erreurs."""
    if not cmp.get("comparable"):
        return f"Désaccords V1 / V3 : non calculés ({cmp.get('raison', '')})."
    d = cmp["desaccords"]
    ids = ", ".join(i for i, _, _ in d[:10]) + (" …" if len(d) > 10 else "")
    txt = (f"Sur les {cmp['communes']} places communes P001–P100 : {cmp['accords']} accords, "
           f"{len(d)} désaccord{'s' if len(d) > 1 else ''}{' (' + ids + ')' if d else ''}, "
           f"{len(cmp['v3_incertaines'])} incertaine(s) en V3 (non comparables). "
           "Un désaccord n'est pas une erreur : sans vérité terrain, on ne sait pas quelle version a raison.")
    if cmp.get("diagnostic"):
        txt += " Comparaison en mode diagnostic (cadrage contourné) : résultat non opérationnel."
    return txt


def compare_place_text(place_id: str, r1: V1.AnalyseV1 | None, r3: P.Analyse | None, info3: dict | None) -> str:
    """Détail d'une place en mode comparaison : V1 puis V3, et la nature de l'écart."""
    p1 = None if r1 is None else next((p for p in r1.places if p.id == place_id), None)
    p3 = None if r3 is None else next((p for p in r3.places if p.id == place_id), None)
    if p1 is None and p3 is not None and place_id > "P100":
        v1_txt = "V1 : hors périmètre (V1 ne traite que P001–P100)"
    elif p1 is None:
        v1_txt = "V1 : aucune prédiction (image refusée par V1)"
    else:
        v1_txt = f"V1 : {ETAT_FR[p1.etat]}"
    v3_txt = "V3 : aucune prédiction" if p3 is None else f"V3 : {ETAT_FR[p3.etat]}"
    if p1 is not None and p3 is not None:
        if p3.etat in ("incertaine", "non_fiable"):
            verdict = "Comparaison impossible : état V3 sans équivalent en V1"
        elif p1.etat == p3.etat:
            verdict = "Accord V1 / V3"
        else:
            verdict = "DÉSACCORD V1 / V3 (pas forcément une erreur de l'une ou l'autre)"
    else:
        verdict = "Comparaison impossible"
    lines = [f"Place : {place_id}", v1_txt, v3_txt, verdict]
    if p3 is not None and info3 is not None:
        lines += [f"V3 · {a} : {b}" for a, b in place_lines(p3, info3) if a not in ("Place", "État")]
    if p1 is not None:
        x1, y1, x2, y2 = p1.bbox_640
        lines.append(f"V1 · zone découpée : rectangle ({x1}, {y1})–({x2}, {y2}) de l'image 640×640")
    return "\n".join(lines)


def side_by_side(left: np.ndarray, right: np.ndarray, titles: tuple[str, str]) -> np.ndarray:
    """Deux images de même hauteur côte à côte, chacune titrée (pour l'enregistrement du mode comparaison)."""
    h = max(left.shape[0], right.shape[0])
    pad = lambda im: np.vstack([im, np.zeros((h - im.shape[0], im.shape[1], 3), np.uint8)]) if im.shape[0] < h else im
    cols = []
    for im, t in zip((pad(left), pad(right)), titles):
        band = np.full((40, im.shape[1], 3), (42, 27, 16), np.uint8)
        cv2.putText(band, t, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (234, 242, 245), 2, cv2.LINE_AA)
        cols.append(np.vstack([band, im]))
    return np.hstack([cols[0], np.full((cols[0].shape[0], 12, 3), (42, 27, 16), np.uint8), cols[1]])


def save_outputs(mode: str, results: dict, png_path: Path, source: str | None, info3: dict | None = None) -> Path:
    """Enregistre l'image annotée et son rapport JSON pour le mode affiché ; refuse un résultat refusé."""
    r1, r3 = results.get("v1"), results.get("v3")
    if mode == "ufpr04":
        r = results.get("ufpr04")
        if r is None or r.statut != "analysee":
            raise ValueError("Aucun résultat UFPR04 à enregistrer.")
        payload = P.report(r, source)
        payload["mode"] = "UFPR04 — 28 places XML, périmètre central"
        return _write_outputs(png_path, P.render(r, show_ids=True), payload)
    if mode == "hybride":
        r = results.get("hybride")
        if r is None or r.statut != "analysee":
            raise ValueError("Aucun résultat hybride à enregistrer.")
        payload = P.report(r, source)
        payload["mode"] = "hybride expérimental"
        payload["vehicules"] = [dict(boite=v.box, score=v.score, classe=v.classe, place=v.place, statut=v.statut)
                                for v in getattr(r, "vehicles", [])]
        return _write_outputs(png_path, H.render(r, show_ids=True), payload)
    if mode == "v3":
        if r3 is None or r3.statut != "analysee":
            raise ValueError("Aucun résultat V3 à enregistrer.")
        return save_result(r3, png_path, source)
    if mode == "v1":
        if r1 is None or r1.statut != "analysee":
            raise ValueError("Aucun résultat V1 à enregistrer.")
        return _write_outputs(png_path, V1.render_v1(r1, show_ids=True), V1.report_v1(r1, source))
    if r1 is None or r3 is None:
        raise ValueError("Les deux versions doivent avoir été exécutées.")
    if r1.statut != "analysee" and r3.statut != "analysee":
        raise ValueError("Les deux versions ont refusé l'image : rien à enregistrer.")
    img = side_by_side(V1.render_v1(r1, show_ids=True), P.render(r3, show_ids=True),
                       ("V1 - 100 places" + (" (REFUSEE)" if r1.statut != "analysee" else
                                              " (DIAGNOSTIC)" if r1.diagnostic else ""),
                        "V3 - 256 regions" + (" (REFUSEE)" if r3.statut != "analysee" else
                                               " (DIAGNOSTIC)" if r3.diagnostic else "")))
    cmp = V1.comparer(r1, r3)
    payload = dict(mode="comparaison V1 / V3", source=source, v1=V1.report_v1(r1, source), v3=P.report(r3, source),
                   comparaison=dict(cmp, desaccords=[dict(id=i, v1=a, v3=b) for i, a, b in cmp.get("desaccords", [])]),
                   avertissement="Désaccords, pas des erreurs : aucune annotation n'est lue par l'application.",
                   pretraitement=V1.PRETRAITEMENT)
    return _write_outputs(png_path, img, payload)


# ============================================================== interface
def run_app(on_ready=None) -> None:  # pragma: no cover - boucle graphique
    import tkinter as tk
    import tkinter.font as tkfont
    from tkinter import filedialog, ttk

    def rrect(c, x1, y1, x2, y2, r, **kw):
        r = max(0.0, min(r, (x2 - x1) / 2, (y2 - y1) / 2))
        pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
               x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
        return c.create_polygon(pts, smooth=True, splinesteps=24, **kw)

    class Card(tk.Canvas):
        def __init__(self, parent, app, pad=14, fill=COL["card"], **kw):
            super().__init__(parent, bg=parent["bg"], highlightthickness=0, bd=0, width=1, height=1, **kw)
            self.app, self.pad, self.fill, self.outline = app, app.S(pad), fill, COL["border"]
            self.inner = tk.Frame(self, bg=fill)
            self.win = self.create_window(self.pad, self.pad, window=self.inner, anchor="nw")
            self.bind("<Configure>", self.redraw)

        def set_outline(self, c):
            self.outline = c
            self.redraw()

        def fit(self):
            self.inner.update_idletasks()
            self.configure(height=self.inner.winfo_reqheight() + 2 * self.pad)

        def redraw(self, _e=None):
            w, h = self.winfo_width(), self.winfo_height()
            if w < 4 or h < 4:
                return
            self.delete("bg")
            rrect(self, 1, 1, w - 2, h - 2, self.app.S(12), fill=self.fill, outline=self.outline, width=1, tags="bg")
            self.tag_lower("bg")
            self.itemconfigure(self.win, width=max(1, w - 2 * self.pad), height=max(1, h - 2 * self.pad))

    class Button(tk.Canvas):
        def __init__(self, parent, app, text, command, primary=False, width=150, height=38):
            super().__init__(parent, width=app.S(width), height=app.S(height), bg=parent["bg"],
                             highlightthickness=0, bd=0, cursor="hand2")
            self.app, self.text, self.command, self.primary = app, text, command, primary
            self.enabled, self.hover = True, False
            self.bind("<Enter>", lambda e: self._set(hover=True))
            self.bind("<Leave>", lambda e: self._set(hover=False))
            self.bind("<ButtonRelease-1>", self._click)
            self.bind("<Configure>", lambda e: self.draw())
            self.draw()

        def _set(self, hover):
            self.hover = hover and self.enabled
            self.draw()

        def set_enabled(self, v):
            self.enabled = v
            self.configure(cursor="hand2" if v else "arrow")
            self.draw()

        def _click(self, e):
            if self.enabled and 0 <= e.x <= self.winfo_width() and 0 <= e.y <= self.winfo_height():
                self.command()

        def draw(self):
            self.delete("all")
            w, h = max(self.winfo_width(), int(self["width"])), max(self.winfo_height(), int(self["height"]))
            if self.primary:
                fill = COL["border"] if not self.enabled else ("#FFFFFF" if self.hover else COL["text"])
                fg, outline = (COL["muted"] if not self.enabled else COL["bg"]), fill
            else:
                fill = COL["border"] if self.hover else COL["card"]
                outline = COL["info"] if self.enabled else COL["border"]
                fg = (COL["text"] if self.hover else COL["info"]) if self.enabled else "#66778A"
            rrect(self, 1, 1, w - 2, h - 2, h / 2 - 1, fill=fill, outline=outline, width=1)
            self.create_text(w / 2, h / 2, text=self.text, fill=fg, font=self.app.f_button)

    class App:
        def __init__(self, root):
            self.root = root
            self.k = max(1.0, root.winfo_fpixels("1i") / 96.0)
            self.model, self.error = None, None
            self.ufpr04, self.ufpr04_error = None, None
            self.v1, self.v1_error = None, None
            self.mode = "ufpr04"               # périmètre de soutenance ; V3 reste accessible
            self.demos = list_demo_images(DEMO_UFPR04)
            self.path: Path | None = None
            self.image: np.ndarray | None = None
            self.results: dict = {}            # "v1" / "v3" -> résultat pour l'image et le mode diagnostic courants
            self.views: dict = {}              # version -> (échelle, décalage x, décalage y) sur le canevas
            self.selected: str | None = None
            self.token, self.busy = 0, False
            self.queue: "queue.Queue" = queue.Queue()
            self.show_ids = tk.BooleanVar(value=False)
            self.show_vehicles = tk.BooleanVar(value=True)
            self.diagnostic = tk.BooleanVar(value=False)
            self._window()
            self._fonts()
            self._styles()
            self.home = tk.Frame(root, bg=COL["bg"])
            self.main = tk.Frame(root, bg=COL["bg"])
            self._build_home()
            self._build_main()
            self.show_home()
            root.after(50, self._load)

        def S(self, v):
            return int(round(v * self.k))

        # ------------------------------------------------------------ mise en place
        def _window(self):
            r = self.root
            r.title("SmartParking — Surveillance intelligente des places de stationnement")
            r.configure(bg=COL["bg"])
            sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
            top, avail = 0, sh
            try:                                   # zone de travail Windows (écran moins la barre des tâches)
                import ctypes
                from ctypes import wintypes
                rect = wintypes.RECT()
                if ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(rect), 0):
                    top, avail = rect.top, rect.bottom - rect.top
            except (AttributeError, OSError):
                pass
            title = self.S(40)                     # barre de titre de la fenêtre
            w, h = min(self.S(1500), sw - self.S(40)), min(self.S(920), avail - title - self.S(16))
            r.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{top + max(0, (avail - h - title) // 2)}")
            r.minsize(min(self.S(1100), w), min(self.S(660), h))

        def _fonts(self):
            fam = set(tkfont.families(self.root))
            pick = lambda *n: next((x for x in n if x in fam), "TkDefaultFont")
            base = pick("Segoe UI Variable Text", "Segoe UI", "Helvetica", "Arial")
            disp = pick("Segoe UI Variable Display", "Segoe UI Semibold", "Segoe UI", "Helvetica", "Arial")
            F = lambda fam_, size, weight="normal": tkfont.Font(family=fam_, size=size, weight=weight)
            self.f_hero, self.f_title, self.f_h2 = F(disp, 30, "bold"), F(disp, 18, "bold"), F(base, 11, "bold")
            self.f_body, self.f_small, self.f_button = F(base, 10), F(base, 9), F(base, 9, "bold")
            self.f_big, self.f_label = F(disp, 26, "bold"), F(base, 8, "bold")

        def _styles(self):
            s = ttk.Style(self.root)
            s.theme_use("clam")
            s.configure("Dark.TCombobox", fieldbackground=COL["card"], background=COL["card"], foreground=COL["text"],
                        arrowcolor=COL["info"], bordercolor=COL["border"], lightcolor=COL["card"], darkcolor=COL["card"])
            s.map("Dark.TCombobox", fieldbackground=[("readonly", COL["card"])], foreground=[("readonly", COL["text"])],
                  selectbackground=[("readonly", COL["card"])], selectforeground=[("readonly", COL["text"])])
            self.root.option_add("*TCombobox*Listbox.background", COL["card"])
            self.root.option_add("*TCombobox*Listbox.foreground", COL["text"])
            self.root.option_add("*TCombobox*Listbox.selectBackground", COL["border"])
            s.configure("Dark.TCheckbutton", background=COL["bg"], foreground=COL["muted"], font=self.f_small)
            s.map("Dark.TCheckbutton", background=[("active", COL["bg"])], foreground=[("active", COL["text"])])
            s.configure("Busy.Horizontal.TProgressbar", troughcolor=COL["card"], background=COL["info"],
                        bordercolor=COL["card"], lightcolor=COL["info"], darkcolor=COL["info"])

        def label(self, parent, text="", font=None, fg=None, **kw):
            return tk.Label(parent, text=text, font=font or self.f_body, fg=fg or COL["text"], bg=parent["bg"],
                            justify="left", anchor="w", **kw)

        # ------------------------------------------------------------ accueil
        def _build_home(self):
            S, h = self.S, self.home
            wrap = tk.Frame(h, bg=COL["bg"])
            wrap.place(relx=0.5, rely=0.46, anchor="center")
            self.label(wrap, "SMARTPARKING", self.f_hero).pack(anchor="w")
            self.label(wrap, "SURVEILLANCE INTELLIGENTE DES PLACES DE STATIONNEMENT", self.f_label,
                       COL["info"]).pack(anchor="w", pady=(0, S(10)))
            self.label(wrap, "Sur la vue UFPR04, SmartParking analyse 28 places annotées au centre de l'image. "
                             "Les zones hors de ces contours ne sont pas surveillées. Les autres versions restent accessibles.",
                       self.f_body, COL["muted"], wraplength=S(820)).pack(anchor="w")
            steps = tk.Frame(wrap, bg=COL["bg"])
            steps.pack(anchor="w", pady=S(22), fill="x")
            for i, (t, d) in enumerate((
                    ("1  Contrôle de l'image", "Format, luminosité, netteté et cadrage de la caméra : une image "
                                               "inexploitable est refusée, jamais analysée en silence."),
                    ("2  Localisation des places", "UFPR04 : 28 places XML dans le périmètre central ; "
                                                   "les places hors contours ne sont pas analysées."),
                    ("3  Classification", "Descripteurs HOG + LBP et SVM linéaire ; une décision trop proche du "
                                          "seuil est déclarée incertaine."))):
                c = Card(steps, self, pad=16)
                c.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else S(12), 0))
                steps.columnconfigure(i, weight=1, uniform="s")
                self.label(c.inner, t, self.f_h2).pack(anchor="w")
                self.label(c.inner, d, self.f_small, COL["muted"], wraplength=S(240)).pack(anchor="w", pady=(S(6), 0))
                c.configure(width=S(268))
                c.after(30, c.fit)
            self.home_status = Card(wrap, self, pad=16)
            self.home_status.pack(anchor="w", fill="x")
            self.home_status_title = self.label(self.home_status.inner, "Chargement du modèle…", self.f_h2, COL["muted"])
            self.home_status_title.pack(anchor="w")
            self.home_status_text = self.label(self.home_status.inner, "", self.f_small, COL["muted"], wraplength=S(700))
            self.home_status_text.pack(anchor="w", pady=(S(4), 0))
            # le texte passe à la ligne selon la largeur RÉELLE de la carte (jamais coupé au bord droit)
            self.home_status.inner.bind("<Configure>", self._wrap_home_status, add="+")
            btns = tk.Frame(wrap, bg=COL["bg"])
            btns.pack(anchor="w", pady=(S(22), 0))
            self.b_start = Button(btns, self, "DÉMARRER L'ANALYSE", self.show_main, primary=True, width=210)
            self.b_start.pack(side="left")
            self.b_home_import = Button(btns, self, "IMPORTER UNE IMAGE…", self.import_image, width=210)
            self.b_home_import.pack(side="left", padx=S(12))
            for b in (self.b_start, self.b_home_import):
                b.set_enabled(False)

        # ------------------------------------------------------------ écran d'analyse
        def _build_main(self):
            S, m = self.S, self.main
            m.columnconfigure(0, weight=1)
            m.rowconfigure(2, weight=1)
            head = tk.Frame(m, bg=COL["bg"])
            head.grid(row=0, column=0, sticky="ew", padx=S(22), pady=(S(16), S(8)))
            Button(head, self, "ACCUEIL", self.show_home, width=100).pack(side="left")
            self.label(head, "  SMARTPARKING", self.f_title).pack(side="left")
            # sélecteur de version dans l'en-tête (V3 par défaut) : pas de rangée supplémentaire
            self.label(head, "VERSION", self.f_label, COL["muted"]).pack(side="left", padx=(S(28), S(8)), pady=(S(4), 0))
            self.mode_buttons = {}
            for md in MODES:
                b = Button(head, self, MODE_LABEL[md], lambda md=md: self.set_mode(md), width=168, height=34)
                b.pack(side="left", padx=(0, S(8)))
                self.mode_buttons[md] = b
            self.status_chip = self.label(head, "", self.f_label, COL["muted"])
            self.status_chip.pack(side="right")
            bar = tk.Frame(m, bg=COL["bg"])
            bar.grid(row=1, column=0, sticky="ew", padx=S(22), pady=(0, S(10)))
            self.label(bar, "IMAGE", self.f_label, COL["muted"]).pack(side="left")
            self.combo = ttk.Combobox(bar, state="readonly", style="Dark.TCombobox", width=46, font=self.f_body,
                                      values=[lbl for _, lbl in self.demos])
            self.combo.pack(side="left", padx=(S(8), S(10)), ipady=S(3))
            self.combo.bind("<<ComboboxSelected>>", lambda e: self.choose_demo(self.combo.current()))
            self.b_import = Button(bar, self, "IMPORTER…", self.import_image, width=120)
            self.b_import.pack(side="left")
            self.b_analyse = Button(bar, self, "ANALYSER", self.start_analysis, primary=True, width=140)
            self.b_analyse.pack(side="left", padx=S(10))
            self.b_save = Button(bar, self, "ENREGISTRER", self.save, width=130)
            self.b_save.pack(side="left")
            ttk.Checkbutton(bar, text="Mode diagnostic (contourner le cadrage)", variable=self.diagnostic,
                            style="Dark.TCheckbutton", command=self.mode_changed).pack(side="right")
            ttk.Checkbutton(bar, text="Numéros des places", variable=self.show_ids, style="Dark.TCheckbutton",
                            command=self.redraw).pack(side="right", padx=S(14))
            ttk.Checkbutton(bar, text="Alertes véhicules", variable=self.show_vehicles, style="Dark.TCheckbutton",
                            command=self.redraw).pack(side="right")
            body = tk.Frame(m, bg=COL["bg"])
            body.grid(row=2, column=0, sticky="nsew", padx=S(22), pady=(0, S(10)))
            body.columnconfigure(0, weight=1)
            body.columnconfigure(1, weight=0, minsize=S(360))
            body.rowconfigure(0, weight=1)
            # image
            left = tk.Frame(body, bg=COL["bg"])
            left.grid(row=0, column=0, sticky="nsew", padx=(0, S(14)))
            left.rowconfigure(0, weight=1)
            left.columnconfigure(0, weight=1)
            self.canvas = tk.Canvas(left, bg=COL["card"], highlightthickness=1, highlightbackground=COL["border"])
            self.canvas.grid(row=0, column=0, sticky="nsew")
            self.canvas.bind("<Configure>", lambda e: self.redraw())
            self.canvas.bind("<Motion>", self.hover)
            self.canvas.bind("<Button-1>", self.click)
            self.canvas.bind("<Leave>", self.leave)
            self.progress = ttk.Progressbar(left, mode="indeterminate", style="Busy.Horizontal.TProgressbar")
            self.banner = Card(left, self, pad=12)
            self.banner.grid(row=2, column=0, sticky="ew", pady=(S(10), 0))
            self.banner_title = self.label(self.banner.inner, "Choisissez une image puis lancez l'analyse.", self.f_h2)
            self.banner_title.pack(anchor="w")
            self.banner_text = self.label(self.banner.inner, "", self.f_small, COL["muted"], wraplength=S(900))
            self.banner_text.pack(anchor="w")
            # retour à la ligne selon la largeur réelle du bandeau (le texte n'est jamais coupé à droite)
            self.banner.inner.bind("<Configure>", lambda e: self._wrap(self.banner_text, self.banner, e.width), add="+")
            self.hover_line = self.label(left, "", self.f_small, COL["muted"])
            self.hover_line.grid(row=3, column=0, sticky="w", pady=(S(6), 0))
            legend = tk.Frame(left, bg=COL["bg"])
            legend.grid(row=4, column=0, sticky="w", pady=(S(4), 0))
            for col, txt in ((COL["free"], "Libre"), (COL["occupied"], "Occupée"), (COL["uncertain"], "Incertaine"),
                             (COL["unreliable"], "Non analysée (géométrie non fiable)")):
                tk.Label(legend, text="■", fg=col, bg=COL["bg"], font=self.f_body).pack(side="left")
                self.label(legend, txt + "    ", self.f_small, COL["muted"]).pack(side="left")
            self.legend_note = self.label(legend, "", self.f_small, COL["muted"])
            self.legend_note.pack(side="left")
            # colonne droite
            right = tk.Frame(body, bg=COL["bg"])
            right.grid(row=0, column=1, sticky="nsew")
            # pack et non grid : le haut (statistiques OU tableau de comparaison) reçoit d'abord sa hauteur,
            # le détail prend le reste (il défile) ; grid répartissait mal un manque de place
            self.stats = tk.Frame(right, bg=COL["bg"])
            self.stats.pack(side="top", fill="x")
            self.stats.columnconfigure((0, 1), weight=1, uniform="c")
            self.cards, self.card_notes = {}, {}
            for i, (key, title, color) in enumerate((("libres", "PLACES LIBRES", COL["free"]),
                                                     ("occupees", "PLACES OCCUPÉES", COL["occupied"]),
                                                     ("incertaines", "INCERTAINES", COL["uncertain"]),
                                                     ("non_fiables", "NON ANALYSÉES", COL["unreliable"]))):
                c = Card(self.stats, self, pad=12)
                c.grid(row=i // 2, column=i % 2, sticky="nsew", padx=(0 if i % 2 == 0 else S(6), 0 if i % 2 else S(6)),
                       pady=(0, S(10)))
                self.label(c.inner, title, self.f_label, COL["muted"]).pack(anchor="w")
                line = tk.Frame(c.inner, bg=COL["card"])
                line.pack(anchor="w", fill="x")
                v = self.label(line, "—", self.f_big, color)
                v.pack(side="left")
                self.cards[key] = v
                # « non prévu par V1 » à côté de la valeur : la carte garde sa hauteur
                self.card_notes[key] = self.label(line, "", self.f_small, COL["muted"], wraplength=S(90))
                self.card_notes[key].pack(side="left", padx=(S(10), 0), pady=(S(6), 0))
                c.configure(height=S(92))
            occ = Card(self.stats, self, pad=12)
            occ.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, S(10)))
            top = tk.Frame(occ.inner, bg=COL["card"])
            top.pack(fill="x")
            self.label(top, "TAUX D'OCCUPATION", self.f_label, COL["muted"]).pack(side="left")
            self.time_label = self.label(top, "", self.f_label, COL["muted"])
            self.time_label.pack(side="right")
            self.rate = self.label(occ.inner, "—", self.f_title)
            self.rate.pack(anchor="w")
            self.rate_bar = tk.Canvas(occ.inner, height=S(8), bg=COL["card"], highlightthickness=0)
            self.rate_bar.pack(fill="x", pady=(S(4), S(4)))
            self.breakdown = self.label(occ.inner, "", self.f_small, COL["muted"])
            self.breakdown.pack(anchor="w")
            occ.configure(height=S(150))
            # mode comparaison : tableau V1 / V3 à la place des cartes (masqué dans les autres modes)
            self.cmp_box = tk.Frame(right, bg=COL["bg"])
            self.cmp_box.columnconfigure(0, weight=1)
            self.cmp_card = Card(self.cmp_box, self, pad=12)
            self.cmp_card.grid(row=0, column=0, sticky="nsew", pady=(0, S(10)))
            self.label(self.cmp_card.inner, "COMPARAISON SUR LA MÊME IMAGE", self.f_label, COL["muted"]).pack(anchor="w")
            self.cmp_table = tk.Frame(self.cmp_card.inner, bg=COL["card"])
            self.cmp_table.pack(fill="x", pady=(S(6), 0))
            self.cmp_table.columnconfigure((1, 2), weight=1, uniform="v")
            self.cmp_summary = ""          # désaccords + rappel du Test : affichés dans le panneau de détail
            det = Card(right, self, pad=12)
            det.pack(side="top", fill="both", expand=True)
            self.det_card = det
            self.label(det.inner, "DÉTAIL D'UNE PLACE", self.f_label, COL["muted"]).pack(anchor="w")
            # vignette à gauche, texte à droite : le texte reste visible même si la fenêtre est courte
            # (zone de texte avec barre de défilement au lieu d'un texte empilé sous la vignette)
            row = tk.Frame(det.inner, bg=COL["card"])
            row.pack(fill="both", expand=True, pady=(S(6), 0))
            row.columnconfigure(1, weight=1)
            row.rowconfigure(0, weight=1)
            self.detail_img = tk.Label(row, bg=COL["card"])
            self.detail_img.grid(row=0, column=0, sticky="nw", padx=(0, S(10)))
            self.detail = tk.Text(row, font=self.f_small, bg=COL["card"], fg=COL["muted"], wrap="word", bd=0,
                                  highlightthickness=0, width=1, height=1, cursor="arrow", padx=0, pady=0,
                                  spacing1=S(1), takefocus=0)
            self.detail.grid(row=0, column=1, sticky="nsew")
            sb = ttk.Scrollbar(row, orient="vertical", command=self.detail.yview)
            sb.grid(row=0, column=2, sticky="ns")
            self.detail.configure(yscrollcommand=sb.set)
            self.set_detail("Cliquez sur une place de l'image.", COL["muted"])
            self.model_line = self.label(m, "", self.f_small, COL["muted"])
            self.model_line.grid(row=3, column=0, sticky="ew", padx=S(22), pady=(0, S(10)))
            # la ligne du bas passe à la ligne selon la largeur réelle de la fenêtre (jamais coupée)
            m.bind("<Configure>", lambda e: self.model_line.configure(wraplength=max(S(400), e.width - S(48))),
                   add="+")

        # ------------------------------------------------------------ navigation et chargement
        def show_home(self):
            self.main.pack_forget()
            self.home.pack(fill="both", expand=True)

        def show_main(self):
            self.home.pack_forget()
            self.main.pack(fill="both", expand=True)
            if self.path is None and self.demos:
                self.combo.current(0)
                self.choose_demo(0)
            self.redraw()

        def _load(self):
            self.model, self.error = load_engine()
            try:
                self.ufpr04 = U.load_model()
            except Exception as exc:
                self.ufpr04_error = str(exc)
                log.warning("UFPR04 indisponible : %s", exc)
            self.v1, self.v1_error = V1.charger_v1()   # chargement indépendant : un échec de V1 ne bloque pas V3
            if self.v1_error:
                log.warning(self.v1_error)
            v1_txt = ("\nVue V1 (version initiale, 100 places) disponible pour la comparaison."
                      if self.v1 is not None else f"\n{self.v1_error} La V3 fonctionne normalement.")
            if self.model is None:
                self.home_status_title.configure(text="MODÈLE V3 INDISPONIBLE", fg=COL["occupied"])
                self.home_status_text.configure(text=self.error + "\nVoir docs/V3_INSTALLATION_ET_UTILISATION.md."
                                                + v1_txt)
                self.home_status.set_outline(COL["occupied"])
                self.status_chip.configure(text="● MODÈLE V3 INDISPONIBLE", fg=COL["occupied"])
            else:
                i = self.model.info
                self.home_status_title.configure(text="SYSTÈME PRÊT", fg=COL["free"])
                self.home_status_text.configure(text=(
                    f"Modèle V3 « {i['variante']['nom']} » chargé. UFPR04 : 28 places, zone centrale seulement. "
                    "Les performances historiques V3 ne sont pas attribuées à cette caméra." + v1_txt))
                self.home_status.set_outline(COL["free"])
                self.status_chip.configure(text="● SYSTÈME PRÊT", fg=COL["free"])
            for b in (self.b_start, self.b_home_import):
                b.set_enabled(self.model is not None or self.v1 is not None)
            self.home_status.after(20, self.home_status.fit)
            self.mode_texts()
            self.update_buttons()

        def mode_texts(self):
            md = self.mode
            note = MODE_NOTE[md]
            if md == "ufpr04" and self.ufpr04 is None:
                note = self.ufpr04_error or "Caméra UFPR04 indisponible."
            if md in ("v1", "compare") and self.v1 is None:
                note = self.v1_error or "V1 indisponible."
            self.legend_note.configure(text=dict(
                ufpr04="28 places centrales XML · hors contours : non surveillé",
                v3="Trait plein = géométrie vérifiée · pointillés = géométrie estimée",
                hybride="Magenta = non associé, ambigu ou région non analysée ; à vérifier",
                v1="V1 : rectangles, ni incertaine ni non analysée",
                compare="Gauche V1 · droite V3 (pointillés = estimée)")[md])
            if md == "ufpr04":
                threshold = self.ufpr04.info["incertitude"]["seuil"] if self.ufpr04 else 0.15
                txt = f"HOG/LBP/SVM V3 figé · seuil UFPR04 {threshold:+.2f} calibré sur Validation · aucune annotation lue pendant l'analyse"
            elif md in ("v3", "hybride") and self.model is not None:
                i = self.model.info
                txt = (f"Modèle V3 · {i['variante']['nom']} · C={i['variante']['C']:g} · seuil {i['incertitude']['seuil']:+.2f}"
                       f" · marge ±{i['incertitude']['marge']:.2f} · aucune annotation n'est lue pendant l'analyse")
            elif md == "v1" and self.v1 is not None:
                txt = f"Modèle V1 · {self.v1.info['mode']} · C={self.v1.info['C']:g} · " + V1.PRETRAITEMENT["V1"]
            elif md == "compare":
                txt = f"Prétraitement V1 : {V1.PRETRAITEMENT['V1']}\nPrétraitement V3 : {V1.PRETRAITEMENT['V3']}"
            else:
                txt = ""
            self.model_line.configure(text=note + ("\n" + txt if txt else ""))
            if md == "compare":
                self.stats.pack_forget()
                self.cmp_box.pack(side="top", fill="x", before=self.det_card)
            else:
                self.cmp_box.pack_forget()
                self.stats.pack(side="top", fill="x", before=self.det_card)

        def set_mode(self, md):
            if md == self.mode or not self.engines_ok(md):
                return
            previous_demo_dirs = {DEMO_DIR.resolve(), DEMO_UFPR04.resolve()}
            was_demo = self.path is not None and self.path.parent.resolve() in previous_demo_dirs
            camera_changed = (self.mode == "ufpr04") != (md == "ufpr04")
            self.mode, self.selected = md, None
            if camera_changed:
                directory = DEMO_UFPR04 if md == "ufpr04" else DEMO_DIR
                self.demos = list_demo_images(directory)
                self.combo.configure(values=[label for _, label in self.demos])
                if was_demo and self.demos:
                    self.combo.current(0)
                    self.choose_demo(0)
            self.mode_texts()
            if self.image is not None and all(v in self.results for v in versions_for(md)):
                self.show_result()                 # déjà calculé pour cette image : affichage immédiat
            elif self.image is not None:
                self.reset_panels("Version changée : cliquez sur ANALYSER.",
                                  "Seules les versions pas encore exécutées sur cette image seront calculées.")
            else:
                self.reset_panels("Choisissez une image puis lancez l'analyse.", "")
            self.redraw()
            self.update_buttons()

        def engines_ok(self, mode=None):
            if (mode or self.mode) == "ufpr04":
                return self.ufpr04 is not None
            return mode_available(mode or self.mode, self.model is not None, self.v1 is not None)

        def update_buttons(self):
            self.b_analyse.set_enabled(self.engines_ok() and self.image is not None and not self.busy)
            self.b_save.set_enabled(self.can_save() and not self.busy)
            self.b_import.set_enabled(not self.busy)
            for md, b in self.mode_buttons.items():
                b.primary = md == self.mode
                b.set_enabled(self.engines_ok(md) or md == self.mode)

        def can_save(self):
            ok = lambda v: self.results.get(v) is not None and self.results[v].statut == "analysee"
            if self.mode == "compare":
                return all(v in self.results for v in ("v1", "v3")) and (ok("v1") or ok("v3"))
            return ok(self.mode)

        def current(self):
            """Résultat de la version affichée seule (modes V1 et V3)."""
            return self.results.get(self.mode) if self.mode != "compare" else None

        # ------------------------------------------------------------ image
        def set_image(self, path: Path, image: np.ndarray):
            self.token += 1                # tout résultat en cours devient périmé
            self.path, self.image, self.results, self.selected = path, image, {}, None
            self.reset_panels("Image chargée : cliquez sur ANALYSER.", f"{path.name} · {image.shape[1]}×{image.shape[0]}")
            self.redraw()
            self.update_buttons()

        def choose_demo(self, idx):
            if idx < 0:
                return
            path = self.demos[idx][0]
            try:
                self.set_image(path, read_image(path))
            except Exception as exc:
                self.reset_panels("IMAGE ILLISIBLE", str(exc), COL["occupied"])

        def import_image(self):
            f = filedialog.askopenfilename(title="Choisir une image du parking",
                                           filetypes=[("Images", "*.jpg *.jpeg *.png"), ("Tous les fichiers", "*.*")])
            if not f:
                return
            if self.main.winfo_manager() == "":
                self.show_main()
            try:
                self.set_image(Path(f), read_image(f))
                self.combo.set("")
            except Exception as exc:
                self.token += 1
                self.path, self.image, self.results = Path(f), None, {}
                self.reset_panels("IMAGE REFUSÉE — FICHIER ILLISIBLE", str(exc), COL["occupied"])
                self.redraw()
                self.update_buttons()

        def mode_changed(self):
            """Case « mode diagnostic » modifiée : tous les résultats (V1 et V3) sont effacés."""
            if self.results or self.busy:
                self.token += 1
                self.results, self.selected = {}, None
                self.reset_panels("Mode modifié : relancez l'analyse.", "Le résultat précédent a été effacé.")
                self.redraw()
                self.update_buttons()

        # ------------------------------------------------------------ analyse
        def start_analysis(self):
            if self.image is None or self.busy or not self.engines_ok():
                return
            need = versions_for(self.mode)
            todo = [v for v in need if v not in self.results] or list(need)
            self.token += 1
            token, image, diag = self.token, self.image, self.diagnostic.get()
            model, v1, ufpr04 = self.model, self.v1, self.ufpr04
            for v in todo:
                self.results.pop(v, None)
            self.selected, self.busy = None, True
            self.reset_panels("ANALYSE EN COURS…", "Versions exécutées : " + " puis ".join(v.upper() for v in todo) +
                              " (contrôle de l'image, cadrage, extraction des places, classification).")
            self.progress.grid(row=1, column=0, sticky="ew", pady=(self.S(6), 0))
            self.progress.start(12)
            self.redraw()
            self.update_buttons()

            def work():
                out = {}
                try:
                    for v in todo:
                        if v == "v1":
                            out[v] = V1.analyse_v1(image, v1, contourner_cadrage=diag)
                        elif v == "hybride":
                            out[v] = H.analyse(image, H.load_model(), H.Detector(), contourner_cadrage=diag)
                        elif v == "ufpr04":
                            out[v] = U.analyse(image, ufpr04, contourner_cadrage=diag)
                        else:
                            out[v] = P.analyse(image, model, contourner_cadrage=diag)
                    self.queue.put((token, out, None))
                except Exception as exc:  # erreur inattendue : message clair, détail en console
                    log.exception("Analyse impossible")
                    self.queue.put((token, None, str(exc)))

            threading.Thread(target=work, daemon=True).start()
            self.root.after(60, self.poll)

        def poll(self):
            try:
                token, res, err = self.queue.get_nowait()
            except queue.Empty:
                self.root.after(60, self.poll)
                return
            if token != self.token:            # résultat périmé (image ou mode diagnostic changés entre-temps)
                if self.busy:
                    self.root.after(60, self.poll)
                return
            self.busy = False
            self.progress.stop()
            self.progress.grid_forget()
            if err:
                self.reset_panels("ERREUR PENDANT L'ANALYSE", err, COL["occupied"])
            else:
                self.results.update(res)
                if all(v in self.results for v in versions_for(self.mode)):
                    self.show_result()
                else:                          # version changée pendant le calcul
                    self.reset_panels("Version changée : cliquez sur ANALYSER.", "")
            self.redraw()
            self.update_buttons()

        def reset_panels(self, title, text, color=None):
            for v in self.cards.values():
                v.configure(text="—")
            for v in self.card_notes.values():
                v.configure(text="")
            self.rate.configure(text="—")
            self.breakdown.configure(text="")
            self.time_label.configure(text="")
            self.rate_bar.delete("all")
            for w in self.cmp_table.winfo_children():
                w.destroy()
            self.cmp_summary = ""
            self.banner_title.configure(text=title, fg=color or COL["text"])
            self.banner_text.configure(text=text)
            self.banner.set_outline(color or COL["border"])
            self.banner.after(10, self.banner.fit)
            self.set_detail("Cliquez sur une place de l'image.", COL["muted"])
            self.detail_img.configure(image="")
            self.hover_line.configure(text="")

        def show_result(self):
            if self.mode == "compare":
                self.show_compare()
            elif self.mode == "v1":
                self.show_v1(self.results["v1"])
            else:
                self.show_v3(self.results[self.mode])

        def show_v3(self, r):
            s = summary(r)
            if r.statut != "analysee":
                self.reset_panels(ETAPE_FR.get(r.etape_refus, "IMAGE REFUSÉE"),
                                  r.message + "\nAucune prédiction n'est affichée pour cette image.", COL["occupied"])
                self.time_label.configure(text=f"ANALYSE {s['temps']}")
                return
            for k in ("libres", "occupees", "incertaines", "non_fiables"):
                self.cards[k].configure(text=s[k])
                self.card_notes[k].configure(text="")
            self.rate.configure(text=s["taux"])
            self.time_label.configure(text=f"ANALYSE {s['temps']}")
            self.draw_rate(s["taux_valeur"])
            ve, es = s["verifiees"], s["estimees"]
            self.breakdown.configure(text=(
                f"Vérifiées ({ve['total']}) : {ve['libre']} libres · {ve['occupee']} occupées · {ve['incertaine']} incertaines\n"
                f"Estimées ({es['total']}) : {es['libre']} libres · {es['occupee']} occupées · {es['incertaine']} incertaines\n"
                "Taux calculé sur les places décidées (libres + occupées)."))
            if self.mode == "ufpr04":
                self.breakdown.configure(text=("Périmètre central : 28 places XML. Les zones hors contours ne sont pas surveillées.\n"
                                               "Taux calculé sur les places décidées (libres + occupées)."))
            c = r.cadrage
            if r.diagnostic:
                title, col = "MODE DIAGNOSTIC — CADRAGE CONTOURNÉ", COL["uncertain"]
                txt = f"Le contrôle de cadrage a refusé l'image ({c.get('raison', '')}). Résultats non garantis."
            else:
                title, col = "IMAGE ACCEPTÉE ET RECALÉE", COL["free"]
                txt = (f"Cadrage conforme : {c.get('inliers', '?')} points statiques cohérents, dérive corrigée "
                       f"{fr_number(c.get('max_corner_shift_px', 0), 2)} px (image 1280×720). Qualité : luminosité "
                       f"{r.qualite['luminosite']:.0f}, netteté {r.qualite['nettete']:.0f}.")
            if r.avertissements:
                txt += "\n⚠ " + "\n⚠ ".join(a for a in r.avertissements if "DIAGNOSTIC" not in a)
                col = COL["uncertain"] if not r.diagnostic else col
            if self.mode == "hybride":
                vs = getattr(r, "vehicles", [])
                txt += (f"\nDétecteur expérimental : {len(vs)} véhicules détectés, "
                        f"{sum(v.statut != 'associé' for v in vs)} à vérifier. "
                        "Un cadre magenta ne prouve pas une place manquante.")
            if self.mode == "ufpr04":
                txt += "\nSeules les 28 places centrales encadrées sont analysées ; le reste de l'image est hors périmètre."
            self.banner_title.configure(text=title, fg=col)
            self.banner_text.configure(text=txt)
            self.banner.set_outline(col)
            self.banner.after(10, self.banner.fit)

        def show_v1(self, r):
            s = summary_v1(r)
            if r.statut != "analysee":
                self.reset_panels("IMAGE REFUSÉE PAR V1 — CADRAGE", (
                    f"{r.message}\nAucune prédiction V1 n'est affichée. Le contrôle de cadrage V1 (image réduite en "
                    "640×640, dérive ≤ 4 px, sans recalage) est strict : il refuse aussi des images de la bonne caméra. "
                    "Le mode diagnostic montre les prédictions V1 malgré le refus, sans valeur opérationnelle."),
                    COL["occupied"])
                self.time_label.configure(text=f"ANALYSE {s['temps']}")
                return
            for k in ("libres", "occupees", "incertaines", "non_fiables"):
                self.cards[k].configure(text=s[k])
                self.card_notes[k].configure(text="non prévu par V1" if k in ("incertaines", "non_fiables") else "")
            self.rate.configure(text=s["taux"])
            self.time_label.configure(text=f"ANALYSE {s['temps']}")
            self.draw_rate(s["taux_valeur"])
            tm = r.temps_ms
            self.breakdown.configure(text=(
                f"V1 : {s['total']} places (P001–P100) · {s['libres']} libres · {s['occupees']} occupées\n"
                "V1 décide toujours : taux calculé sur ses 100 places.\n"
                f"Réduction 640×640 {fr_number(tm['reduction'], 0)} ms · descripteurs {fr_number(tm['descripteurs'], 0)} ms"
                f" · SVM {fr_number(tm['svm'], 1)} ms"))
            c = r.cadrage
            if r.diagnostic:
                title, col = "MODE DIAGNOSTIC — CADRAGE V1 CONTOURNÉ", COL["uncertain"]
                txt = (f"Le contrôle de cadrage V1 a refusé l'image ({c.get('raison', '')}). Prédictions affichées "
                       "pour diagnostic seulement : ce n'est PAS un résultat opérationnel.")
            else:
                title, col = "IMAGE ACCEPTÉE PAR V1", COL["free"]
                txt = (f"Cadrage V1 conforme : {c.get('inliers', '?')} points cohérents sur {c.get('matches', '?')}, "
                       f"dérive {fr_number(c.get('max_corner_shift_px', 0), 2)} px, résidu "
                       f"{fr_number(c.get('median_residual_px', 0), 2)} px (image réduite en 640×640, sans recalage).")
            self.banner_title.configure(text=title, fg=col)
            self.banner_text.configure(text=txt)
            self.banner.set_outline(col)
            self.banner.after(10, self.banner.fit)

        def show_compare(self):
            r1, r3 = self.results.get("v1"), self.results.get("v3")
            for w in self.cmp_table.winfo_children():
                w.destroy()
            S = self.S
            for col, txt in enumerate(("", "V1", "V3")):
                self.label(self.cmp_table, txt, self.f_label, COL["info"]).grid(row=0, column=col, sticky="w",
                                                                                 padx=(0, S(6)))
            for row, (lab, a, b) in enumerate(compare_rows(r1, r3), start=1):
                self.label(self.cmp_table, lab, self.f_small, COL["muted"], wraplength=S(110)).grid(
                    row=row, column=0, sticky="nw", padx=(0, S(6)), pady=S(1))
                for col, v in ((1, a), (2, b)):
                    fg = COL["occupied"] if v == "REFUSÉE" else COL["text"]
                    self.label(self.cmp_table, v, self.f_small, fg, wraplength=S(110)).grid(
                        row=row, column=col, sticky="nw", padx=(0, S(6)), pady=S(1))
            perf = V1.performance_test(EVALUATION_TEST, self.v1.info if self.v1 else None,
                                       self.model.info if self.model else None)
            self.cmp_summary = (compare_text(V1.comparer(r1, r3)) + "\n\n" + perf + " Les compteurs du tableau "
                                "décrivent cette image seulement : ils ne mesurent pas la performance.")
            self.set_detail(self.cmp_summary + "\n\nCliquez sur une place pour comparer V1 et V3.", COL["text"])
            self.cmp_card.after(20, self.cmp_card.fit)
            refused = [r for r in (r1, r3) if r is not None and r.statut != "analysee"]
            diag = [r for r in (r1, r3) if r is not None and r.statut == "analysee" and r.diagnostic]
            col = COL["occupied"] if refused else COL["uncertain"] if diag else COL["free"]
            title = f"V1 : {statut_court(r1).upper()}   ·   V3 : {statut_court(r3, recale=True).upper()}"
            self.banner_title.configure(text=title, fg=col)
            self.banner_text.configure(text=(
                f"V1 — cadrage {_cadrage_v1(r1)}\nV3 — cadrage {_cadrage_v3(r3)}" +
                ("\nUne version qui refuse l'image n'affiche aucune prédiction." if refused else "") +
                ("\nMode diagnostic : un cadrage refusé a été contourné, résultat non opérationnel." if diag else "")))
            self.banner.set_outline(col)
            self.banner.after(10, self.banner.fit)

        def draw_rate(self, v):
            self.rate_bar.update_idletasks()
            w, h = self.rate_bar.winfo_width(), self.S(8)
            self.rate_bar.delete("all")
            rrect(self.rate_bar, 0, 0, w, h, h / 2, fill=COL["border"], outline="")
            if v:
                rrect(self.rate_bar, 0, 0, max(h, w * v), h, h / 2, fill=COL["occupied"], outline="")

        # ------------------------------------------------------------ dessin et interaction
        def redraw(self):
            c, S = self.canvas, self.S
            c.delete("all")
            self.views, self.photos = {}, []
            cw, ch = c.winfo_width(), c.winfo_height()
            if cw < 10 or ch < 10:
                return
            if self.image is None:
                c.create_text(cw / 2, ch / 2, text="Aucune image", fill=COL["muted"], font=self.f_body)
                return
            if self.mode == "compare":
                gap, top = S(10), S(26)
                half = (cw - gap) / 2
                boxes = {"v1": (0, top, half, ch - top), "v3": (half + gap, top, half, ch - top)}
                for v, txt in (("v1", "V1 — 100 places (rectangles, image réduite en 640×640)"),
                               ("v3", "V3 — 256 régions (image 1280×720 recalée)")):
                    c.create_text(boxes[v][0] + S(4), S(5), anchor="nw", text=txt, fill=COL["info"], font=self.f_label)
            else:
                boxes = {self.mode: (0, 0, cw, ch)}
            for v, (x0, y0, bw, bh) in boxes.items():
                r = self.results.get(v)
                ok = r is not None and r.statut == "analysee"
                if ok:
                    rend = H.render if v == "hybride" else P.render if v in ("v3", "ufpr04") else V1.render_v1
                    kw = dict(show_ids=self.show_ids.get(), highlight=self.selected)
                    if v == "hybride":
                        kw["show_vehicles"] = self.show_vehicles.get()
                    img = rend(r, **kw)
                else:
                    img = self.image
                w, h = fit_size(img.shape[1], img.shape[0], max(4, bw - 4), max(4, bh - 4))
                ox, oy = x0 + (bw - w) / 2, y0 + (bh - h) / 2
                photo = tk.PhotoImage(data=bgr_to_png_b64(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)))
                self.photos.append(photo)
                c.create_image(ox, oy, image=photo, anchor="nw")
                if ok:
                    self.views[v] = (img.shape[1] / w, ox, oy, w, h)
                elif r is not None and self.mode == "compare":   # version qui a refusé l'image : aucune prédiction
                    t = c.create_text(ox + w / 2, oy + h / 2, text=f"{v.upper()} : IMAGE REFUSÉE\naucune prédiction",
                                      fill=COL["occupied"], font=self.f_h2, justify="center")
                    x1, y1, x2, y2 = c.bbox(t)
                    rb = c.create_rectangle(x1 - S(10), y1 - S(6), x2 + S(10), y2 + S(6), fill=COL["bg"],
                                            outline=COL["occupied"], width=S(2))
                    c.tag_raise(t, rb)
            if self.selected:
                for v in self.views:
                    self._tag(v, self.selected, "lbl_sel")

        def _tag(self, version, place_id, tag):
            """Numéro agrandi (place survolée ou sélectionnée), dessiné sur le canevas au-dessus de la place."""
            r, view = self.results.get(version), self.views.get(version)
            p = None if r is None else next((q for q in r.places if q.id == place_id), None)
            if p is None or view is None:
                return
            c, S = self.canvas, self.S
            x, y = label_anchor(p.polygon, view[:3])
            t = c.create_text(x, y - S(6), text=p.id, anchor="s", fill=COL["text"], font=self.f_h2, tags=tag)
            x1, y1, x2, y2 = c.bbox(t)
            if y1 < view[2] + S(2):                         # trop haut : on passe sous la place
                c.move(t, 0, view[2] + S(2) - y1)
                x1, y1, x2, y2 = c.bbox(t)
            r = c.create_rectangle(x1 - S(5), y1 - S(2), x2 + S(5), y2 + S(2), fill=COL["bg"],
                                   outline=COL[ETAT_COL[p.etat]], width=S(2), tags=tag)
            c.tag_raise(t, r)

        def _place_at(self, e):
            """(version, place) sous le pointeur, ou (None, None)."""
            for v, (k, ox, oy, w, h) in self.views.items():
                if ox <= e.x <= ox + w and oy <= e.y <= oy + h:
                    return v, pick_place(self.results[v], (e.x - ox) * k, (e.y - oy) * k)
            return None, None

        def leave(self, _e=None):
            self.canvas.delete("lbl_hover")
            if self.views:
                self.hover_line.configure(text="")

        def hover(self, e):
            v, p = self._place_at(e)
            self.canvas.delete("lbl_hover")
            if p is None:
                self.hover_line.configure(text="")
                return
            if p.id != self.selected:
                for vv in self.views:
                    self._tag(vv, p.id, "lbl_hover")
            if self.mode == "compare":
                txt = " • ".join(compare_place_text(p.id, self.results.get("v1"), self.results.get("v3"),
                                                    None).split("\n")[:4])
            elif v == "v1":
                txt = f"Place {p.id} • V1 : {ETAT_FR[p.etat]} • rectangle V1 (pas de score, pas de classe incertaine)"
            else:
                fiab = dict(verifiee="vérifiée", estimee="estimée", non_fiable="non fiable")[p.fiabilite]
                sc = "" if p.score is None else f" • score SVM {p.score:+.2f}"
                txt = f"Place {p.id} • {ETAT_FR[p.etat]} • géométrie {fiab}{sc}"
            self.hover_line.configure(text=txt)

        def click(self, e):
            v, p = self._place_at(e)
            if p is None:
                return
            self.selected = p.id
            if self.mode == "compare":
                r1, r3 = self.results.get("v1"), self.results.get("v3")
                self.set_detail(compare_place_text(p.id, r1, r3, self.model.info if self.model else None), COL["text"])
                vigs = [q.vignette for r in (r1, r3) if r is not None
                        for q in r.places if q.id == p.id and q.vignette is not None]
            elif v == "v1":
                self.set_detail(detail_text_v1(p), COL["text"])
                vigs = [p.vignette] if p.vignette is not None else []
            else:
                info = self.ufpr04.info if v == "ufpr04" else self.model.info
                self.set_detail(detail_text(p, info), COL["text"])
                vigs = [p.vignette] if p.vignette is not None else []
            if vigs:
                n = self.S(80)
                tiles = [cv2.resize(g, (n, n), interpolation=cv2.INTER_NEAREST) for g in vigs]
                sep = np.full((n, self.S(6), 3), (42, 27, 16), np.uint8)
                big = tiles[0] if len(tiles) == 1 else np.hstack([tiles[0], sep, tiles[1]])
                self.detail_photo = tk.PhotoImage(data=bgr_to_png_b64(big))
                self.detail_img.configure(image=self.detail_photo)
            else:
                self.detail_img.configure(image="")
            self.redraw()

        def set_detail(self, text, color):
            self.detail.configure(state="normal", fg=color)
            self.detail.delete("1.0", "end")
            self.detail.insert("1.0", text)
            self.detail.configure(state="disabled")
            self.detail.yview_moveto(0)

        def _wrap(self, label, card, width):
            w = max(self.S(200), width - self.S(4))
            if int(label.cget("wraplength")) != w:
                label.configure(wraplength=w)
                card.after_idle(card.fit)

        def _wrap_home_status(self, e):
            w = max(self.S(200), e.width - self.S(4))
            if int(self.home_status_text.cget("wraplength")) != w:
                self.home_status_text.configure(wraplength=w)
                self.home_status.after_idle(self.home_status.fit)

        def save(self):
            if not self.can_save():
                return
            ARTIFACTS.mkdir(exist_ok=True)
            stem = (self.path.stem if self.path else "image")[:40]
            name = f"smartparking_{self.mode}_{stem}_{datetime.now():%Y%m%d_%H%M%S}.png"
            f = filedialog.asksaveasfilename(title="Enregistrer le résultat", initialdir=str(ARTIFACTS),
                                             initialfile=name, defaultextension=".png", filetypes=[("PNG", "*.png")])
            if not f:
                return
            try:
                js = save_outputs(self.mode, self.results, Path(f), str(self.path) if self.path else None)
                self.hover_line.configure(text=f"Enregistré : {Path(f).name} et {js.name}")
            except Exception as exc:
                self.banner_text.configure(text=f"Enregistrement impossible : {exc}")

    root = tk.Tk()
    app = App(root)
    if on_ready is not None:
        root.after(100, lambda: on_ready(app))
    root.mainloop()


def main() -> None:  # pragma: no cover - point d'entrée graphique
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s : %(message)s")
    from smartparking.app_premium import main as premium_main
    premium_main()


if __name__ == "__main__":
    main()
