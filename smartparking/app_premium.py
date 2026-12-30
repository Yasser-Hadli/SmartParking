"""Interface locale SmartParking AI ; le moteur de vision reste dans pipeline_ufpr04."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from tkinter import Canvas, filedialog, messagebox

import cv2
import customtkinter as ctk
from PIL import Image, ImageTk

from smartparking import dataset_v3 as D, pipeline_ufpr04 as U, pipeline_v3 as P

ROOT = P.ROOT
HISTORY_DIR = Path(os.environ.get("SMARTPARKING_HISTORY_DIR", ROOT / "artifacts" / "historique_smartparking"))
BG, SIDE, PANEL, PANEL2 = "#07121f", "#0b1929", "#102437", "#142d41"
TEXT, MUTED, TEAL, BLUE = "#eef8fb", "#9ab0bd", "#30dfc4", "#448fff"
GREEN, RED, YELLOW, GREY = "#37d4a3", "#f2757e", "#f7c65a", "#8795a1"
BORDER = "#244256"
FONT = "Segoe UI"


def load_history(directory: Path = HISTORY_DIR) -> list[dict]:
    path = directory / "historique.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def write_history(entries: list[dict], directory: Path = HISTORY_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / ("historique_" + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, directory / "historique.json")
    finally:
        if tmp.exists():
            tmp.unlink()


def make_record(result: P.Analyse, source: str, original, directory: Path = HISTORY_DIR) -> dict:
    """Persiste les images et le bilan réel, y compris les refus, sans modifier la source."""
    directory.mkdir(parents=True, exist_ok=True)
    key = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
    thumb_name, result_name = key + "_apercu.jpg", None
    h, w = original.shape[:2]
    thumb = cv2.resize(original, (320, max(1, round(h * 320 / w))), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", thumb)
    if not ok:
        raise ValueError("Impossible de créer la miniature.")
    (directory / thumb_name).write_bytes(encoded.tobytes())
    counts = None
    if result.statut == "analysee":
        counts = result.bilan()["toutes"]
        result_name = key + "_resultat.png"
        ok, encoded = cv2.imencode(".png", P.render(result, show_ids=True))
        if not ok:
            raise ValueError("Impossible d'enregistrer le résultat.")
        (directory / result_name).write_bytes(encoded.tobytes())
    return dict(id=key, date=datetime.now().isoformat(timespec="seconds"), source=source,
                statut=result.statut, message=result.message, etape_refus=result.etape_refus,
                temps_ms=result.temps_ms.get("total", 0), comptes=counts,
                places=[dict(id=p.id, etat=p.etat, score=p.score, fiabilite=p.fiabilite, motif=p.motif)
                        for p in result.places],
                miniature=thumb_name, image_resultat=result_name, camera="UFPR04 · 28 places centrales")


def export_record(record: dict, destination: Path, directory: Path = HISTORY_DIR) -> None:
    """Archive portable contenant le bilan et les images disponibles."""
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("analyse.json", json.dumps(record, ensure_ascii=False, indent=2))
        for field in ("miniature", "image_resultat"):
            name = record.get(field)
            if name and Path(name).name == name and (directory / name).is_file():
                archive.write(directory / name, name)


def performance_data() -> dict | None:
    path = ROOT / "models/ufpr04/evaluation_demo_summary.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def descriptor_data() -> list[dict]:
    try:
        data = json.loads((ROOT / "docs/figures/etude_comparative/resultats.json").read_text(encoding="utf-8"))
        rows = data["resultats"]
        return [next(r for r in rows if r.get("groupe") == "descripteur" and r.get("descripteur") == key)
                for key in ("hog", "lbp")] + [next(r for r in rows if r.get("groupe") == "reference")]
    except (OSError, ValueError, KeyError, StopIteration):
        return []


class SmartParkingApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        # CustomTkinter multiplie les dimensions par le DPI Windows ; compenser
        # pour conserver une interface entière sur les écrans de présentation.
        dpi = ctk.ScalingTracker.get_window_dpi_scaling(self)
        factor = min(1.0, 1.0 / max(dpi, 1.0))
        ctk.set_widget_scaling(min(1.1, 1.1 / max(dpi, 1.0)))
        ctk.set_window_scaling(factor)
        self.title("SmartParking AI — Supervision intelligente")
        self.geometry(f"{min(1500, self.winfo_screenwidth()-40)}x{min(900, self.winfo_screenheight()-80)}")
        self.minsize(1000, 650)
        self.configure(fg_color=BG)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.history = load_history()
        self.current_record = self.history[0] if self.history else None
        self.analysis_record = None
        self.image = None
        self.path = None
        self.result = None
        self.model = None
        self.model_error = None
        self.busy = False
        self.token = 0
        self.page = "Tableau de bord"
        self.messages = queue.Queue()
        self.show_ids = ctk.BooleanVar(value=True)
        self.show_ids.trace_add("write", lambda *_: self.refresh_previews())
        self.demo_files = sorted((ROOT / "demo_images/ufpr04").glob("*.jpg"))
        self.nav = {}
        self._sidebar()
        self.content = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        self.content.grid(row=0, column=1, sticky="nsew")
        self.show_page("Tableau de bord")
        threading.Thread(target=self._load_model, daemon=True).start()
        self.after(100, self._poll)

    def font(self, size, weight="normal"):
        return ctk.CTkFont(family=FONT, size=size, weight=weight)

    def label(self, parent, text, size=13, color=TEXT, weight="normal", **kwargs):
        return ctk.CTkLabel(parent, text=text, text_color=color, font=self.font(size, weight), **kwargs)

    def card(self, parent, **kwargs):
        return ctk.CTkFrame(parent, fg_color=PANEL, border_width=1, border_color=BORDER, corner_radius=16, **kwargs)

    def button(self, parent, text, command, secondary=False, **kwargs):
        return ctk.CTkButton(parent, text=text, command=command, height=40, corner_radius=10,
                             fg_color=PANEL2 if secondary else TEAL, hover_color="#1e4557" if secondary else "#21bda7",
                             text_color=TEXT if secondary else "#052127", font=self.font(13, "bold"), **kwargs)

    def _sidebar(self):
        side = ctk.CTkFrame(self, width=220, fg_color=SIDE, corner_radius=0)
        side.grid(row=0, column=0, sticky="nsew")
        side.grid_propagate(False)
        self.label(side, "◈  SMARTPARKING", 18, TEAL, "bold").pack(anchor="w", padx=22, pady=(28, 0))
        self.label(side, "AI  /  VISION SYSTEM", 10, MUTED, "bold").pack(anchor="w", padx=26, pady=(2, 34))
        self.label(side, "ESPACE DE TRAVAIL", 10, MUTED, "bold").pack(anchor="w", padx=24, pady=(0, 10))
        for name, icon in (("Tableau de bord", "▦"), ("Analyse intelligente", "◉"),
                           ("Historique des analyses", "◷"), ("Performances du modèle", "▤"),
                           ("À propos du projet", "◇")):
            btn = ctk.CTkButton(side, text=f"{icon}    {name}", anchor="w", height=43, corner_radius=10,
                                fg_color="transparent", hover_color=PANEL2, text_color=MUTED,
                                font=self.font(12), command=lambda n=name: self.show_page(n))
            btn.pack(fill="x", padx=12, pady=3)
            self.nav[name] = btn
        ctk.CTkFrame(side, fg_color=BORDER, height=1).pack(fill="x", padx=22, pady=(28, 18))
        self.label(side, "CAMÉRA ACTIVE", 10, MUTED, "bold").pack(anchor="w", padx=24)
        self.label(side, "●  UFPR04", 13, TEAL, "bold").pack(anchor="w", padx=24, pady=(4, 0))
        self.label(side, "28 places · zone centrale", 11, MUTED).pack(anchor="w", padx=24)
        self.label(side, "EMSI  /  VISION ARTIFICIELLE", 9, MUTED).pack(side="bottom", anchor="w", padx=22, pady=20)

    def _load_model(self):
        try:
            self.messages.put(("model", U.load_model(), None))
        except Exception as exc:
            self.messages.put(("model", None, str(exc)))

    def _poll(self):
        try:
            while True:
                kind, value, error = self.messages.get_nowait()
                if kind == "model":
                    self.model, self.model_error = value, error
                    if self.page == "Analyse intelligente":
                        self.show_page(self.page)
                elif kind == "analysis":
                    token, result, original, path = value
                    if token != self.token:
                        continue
                    self.busy = False
                    self.result = result
                    try:
                        record = make_record(result, str(path), original)
                        self.history.insert(0, record)
                        write_history(self.history)
                        self.current_record = record
                    except Exception as exc:
                        self.current_record = dict(statut=result.statut, message=f"{result.message} Historique : {exc}",
                                                   comptes=result.bilan()["toutes"] if result.statut == "analysee" else None,
                                                   temps_ms=result.temps_ms.get("total", 0))
                    self.analysis_record = self.current_record
                    self.show_page(self.page)
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(100, self._poll)

    def show_page(self, name):
        self.page = name
        for label, btn in self.nav.items():
            btn.configure(fg_color=PANEL2 if label == name else "transparent",
                          text_color=TEAL if label == name else MUTED)
        for child in self.content.winfo_children():
            child.destroy()
        self.preview_canvases = []
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(1, weight=1)
        top = ctk.CTkFrame(self.content, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=30, pady=(24, 14))
        self.label(top, name.upper(), 11, TEAL, "bold").pack(anchor="w")
        heading = {"Tableau de bord": "Vue d’ensemble", "Analyse intelligente": "Analyse du parking",
                   "Historique des analyses": "Historique des analyses", "Performances du modèle": "Performances & méthode",
                   "À propos du projet": "À propos de SmartParking AI"}[name]
        self.label(top, heading, 27, TEXT, "bold").pack(anchor="w")
        self.label(top, "UFPR04  /  Surveillance limitée aux 28 places centrales", 12, MUTED).pack(anchor="w", pady=(3, 0))
        body = ctk.CTkScrollableFrame(self.content, fg_color="transparent", corner_radius=0)
        body.grid(row=1, column=0, sticky="nsew", padx=20, pady=(0, 12))
        body.grid_columnconfigure(0, weight=1)
        {"Tableau de bord": self.dashboard, "Analyse intelligente": self.analysis_page,
         "Historique des analyses": self.history_page, "Performances du modèle": self.performance_page,
         "À propos du projet": self.about_page}[name](body)

    def stat_card(self, parent, title, value, subtitle, color):
        frame = self.card(parent)
        self.label(frame, title.upper(), 10, MUTED, "bold").pack(anchor="w", padx=17, pady=(15, 2))
        self.label(frame, str(value), 27, color, "bold").pack(anchor="w", padx=17)
        self.label(frame, subtitle, 11, MUTED).pack(anchor="w", padx=17, pady=(0, 15))
        return frame

    def dashboard(self, body):
        r = self.current_record or {}
        counts = r.get("comptes") or {}
        cards = ctk.CTkFrame(body, fg_color="transparent")
        cards.grid(row=0, column=0, sticky="ew", pady=(4, 16))
        for i in range(4): cards.grid_columnconfigure(i, weight=1, uniform="cards")
        for i, (title, key, sub, color) in enumerate((("Surveillées", "total", "périmètre actif", BLUE),
                                                       ("Libres", "libre", "places disponibles", GREEN),
                                                       ("Occupées", "occupee", "places occupées", RED),
                                                       ("Incertaines", "incertaine", "à vérifier", YELLOW))):
            self.stat_card(cards, title, counts.get(key, "—"), sub, color).grid(row=0, column=i, sticky="nsew", padx=(0, 10 if i < 3 else 0))
        row = ctk.CTkFrame(body, fg_color="transparent")
        row.grid(row=1, column=0, sticky="nsew")
        row.grid_columnconfigure(0, weight=3); row.grid_columnconfigure(1, weight=2)
        left = self.card(row); left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self.label(left, "Dernière analyse", 17, TEXT, "bold").pack(anchor="w", padx=20, pady=(19, 3))
        status = "Aucune analyse réalisée" if not r else ("Analyse terminée" if r.get("statut") == "analysee" else "Analyse refusée / erreur")
        self.label(left, status, 12, TEAL if counts else MUTED).pack(anchor="w", padx=20)
        name = Path(r.get("source", "")).name if r else "Sélectionnez une image pour commencer."
        self.label(left, name, 12, MUTED, wraplength=480).pack(anchor="w", padx=20, pady=(8, 0))
        if r and not counts:
            self.label(left, r.get("message", ""), 12, YELLOW, wraplength=480, justify="left").pack(anchor="w", padx=20, pady=(6, 0))
        values = ctk.CTkFrame(left, fg_color="transparent"); values.pack(fill="x", padx=20, pady=16)
        rate = counts.get("taux_occupation")
        self.label(values, "TAUX D'OCCUPATION", 10, MUTED, "bold").grid(row=0, column=0, sticky="w")
        self.label(values, "—" if rate is None else f"{rate*100:.1f} %", 25, TEXT, "bold").grid(row=1, column=0, sticky="w", padx=(0, 50))
        self.label(values, "TEMPS DE TRAITEMENT", 10, MUTED, "bold").grid(row=0, column=1, sticky="w")
        self.label(values, "—" if not r else f"{r.get('temps_ms', 0)/1000:.2f} s", 25, TEXT, "bold").grid(row=1, column=1, sticky="w")
        self.button(left, "NOUVELLE ANALYSE  →", lambda: self.show_page("Analyse intelligente"), width=190).pack(anchor="w", padx=20, pady=(0, 20))
        right = self.card(row); right.grid(row=0, column=1, sticky="nsew")
        self.label(right, "Répartition des places", 17, TEXT, "bold").pack(anchor="w", padx=20, pady=(19, 0))
        canvas = Canvas(right, width=220, height=190, bg=PANEL, highlightthickness=0)
        canvas.pack(pady=(0, 0))
        vals = [counts.get(k, 0) for k in ("libre", "occupee", "incertaine", "non_fiable")]
        total = sum(vals)
        canvas.create_oval(40, 15, 180, 155, outline=BORDER, width=18)
        if total:
            angle = 90
            for value, color in zip(vals, (GREEN, RED, YELLOW, GREY)):
                if value:
                    extent = -360 * value / total
                    canvas.create_arc(40, 15, 180, 155, start=angle, extent=extent, style="arc", outline=color, width=18)
                    angle += extent
        canvas.create_text(110, 75, text=str(total) if counts else "—", fill=TEXT, font=(FONT, 25, "bold"))
        canvas.create_text(110, 103, text="PLACES", fill=MUTED, font=(FONT, 9))
        legend = ctk.CTkFrame(right, fg_color="transparent")
        legend.pack(padx=12, pady=(0, 20))
        for name, color in (("Libres", GREEN), ("Occupées", RED), ("Incertaines", YELLOW), ("Non analysées", GREY)):
            self.label(legend, "● " + name, 11, color).pack(side="left", padx=5)

    def analysis_page(self, body):
        controls = self.card(body); controls.grid(row=0, column=0, sticky="ew", pady=(2, 12))
        top = ctk.CTkFrame(controls, fg_color="transparent"); top.pack(fill="x", padx=16, pady=14)
        names = [p.name for p in self.demo_files]
        self.combo = ctk.CTkComboBox(top, values=names or ["Aucune image disponible"], width=260, height=40,
                                     fg_color=SIDE, border_color=BORDER, button_color=PANEL2, text_color=TEXT,
                                     dropdown_fg_color=PANEL, command=self.select_demo)
        self.combo.pack(side="left", padx=(0, 9))
        self.combo.set(self.path.name if self.path in self.demo_files else "Choisir une image de démonstration")
        self.button(top, "IMPORTER", self.import_image, secondary=True, width=110).pack(side="left", padx=(0, 9))
        self.button(top, "ANALYSER LE PARKING", self.start_analysis, width=200,
                    state="normal" if self.model is not None and self.image is not None and not self.busy else "disabled").pack(side="left")
        self.button(top, "MODES AVANCÉS ↗", self.advanced, secondary=True, width=150).pack(side="right")
        options = ctk.CTkFrame(controls, fg_color="transparent"); options.pack(fill="x", padx=18, pady=(0, 12))
        ctk.CTkCheckBox(options, text="Afficher les identifiants", variable=self.show_ids, width=190,
                        fg_color=TEAL, hover_color=BLUE, text_color=TEXT, font=self.font(12)).pack(side="left")
        legend = ctk.CTkFrame(options, fg_color="transparent"); legend.pack(side="left", padx=10)
        for name, color in (("Libre", GREEN), ("Occupée", RED), ("Incertaine", YELLOW), ("Non analysée", GREY)):
            self.label(legend, "● " + name, 11, color).pack(side="left", padx=6)
        if self.busy:
            bar = ctk.CTkProgressBar(controls, mode="indeterminate", progress_color=TEAL, height=5)
            bar.pack(fill="x", padx=18, pady=(0, 10)); bar.start()
            status, color = "Analyse en cours…", TEAL
        elif self.model_error:
            status, color = "Modèle indisponible : " + self.model_error, RED
        elif self.model is None:
            status, color = "Chargement et vérification du modèle…", MUTED
        elif self.analysis_record and self.analysis_record.get("statut") != "analysee":
            status, color = "Analyse refusée : " + self.analysis_record.get("message", ""), YELLOW
        else:
            status, color = "Image entière · seules les 28 places encadrées sont surveillées", MUTED
        self.label(controls, status, 11, color, wraplength=950, justify="left").pack(anchor="w", padx=18, pady=(0, 12))
        images = ctk.CTkFrame(body, fg_color="transparent"); images.grid(row=1, column=0, sticky="ew")
        for i in (0, 1): images.grid_columnconfigure(i, weight=1, uniform="images")
        for i, (title, kind) in enumerate((("IMAGE ORIGINALE", "original"), ("IMAGE ANALYSÉE", "result"))):
            card = self.card(images); card.grid(row=0, column=i, sticky="nsew", padx=(0, 6) if i == 0 else (6, 0))
            head = ctk.CTkFrame(card, fg_color="transparent"); head.pack(fill="x", padx=15, pady=(12, 4))
            self.label(head, title, 11, MUTED, "bold").pack(side="left")
            self.label(head, "Cliquer pour agrandir ↗", 10, TEAL).pack(side="right")
            preview_height = max(240, min(420, int(self.winfo_height() * .34)))
            canvas = Canvas(card, bg=SIDE, height=preview_height, highlightthickness=0, cursor="hand2")
            canvas.pack(fill="both", expand=True, padx=10, pady=(0, 10))
            canvas.bind("<Configure>", lambda e, c=canvas, k=kind: self.draw_preview(c, k))
            canvas.bind("<Button-1>", lambda e, k=kind: self.open_zoom(k))
            self.preview_canvases.append((canvas, kind))
        c = self.analysis_record.get("comptes") if self.analysis_record else None
        self.label(body, "—" if not c else f"{c['total']} surveillées     {c['libre']} libres     {c['occupee']} occupées     {c['incertaine']} incertaines    ·    {self.analysis_record['temps_ms']/1000:.2f} s",
                   13, TEXT, "bold").grid(row=2, column=0, sticky="w", padx=4, pady=15)
        self.after(50, self.refresh_previews)

    def select_demo(self, name):
        path = next((p for p in self.demo_files if p.name == name), None)
        if path: self.set_image(path)

    def import_image(self):
        path = filedialog.askopenfilename(title="Sélectionner une image", filetypes=[("Images", "*.jpg *.jpeg *.png"), ("Tous les fichiers", "*.*")])
        if path: self.set_image(Path(path))

    def set_image(self, path):
        try:
            image = D.read_bgr(path)
        except Exception as exc:
            self.token += 1
            self.busy = False
            self.image = self.path = self.result = None
            self.analysis_record = dict(statut="erreur", message=str(exc), comptes=None, temps_ms=0)
            self.show_page("Analyse intelligente")
            return
        self.token += 1
        self.busy = False
        self.image, self.path, self.result = image, Path(path).resolve(), None
        self.analysis_record = None
        self.show_page("Analyse intelligente")

    def start_analysis(self):
        if self.busy or self.image is None or self.model is None: return
        self.token += 1
        token, image, path, model = self.token, self.image.copy(), self.path, self.model
        self.busy, self.result, self.analysis_record = True, None, None
        self.show_page("Analyse intelligente")
        def work():
            started = time.perf_counter()
            try: result = U.analyse(image, model)
            except Exception as exc:
                result = P.Analyse("erreur", "execution", str(exc), [], {}, {}, [],
                                   {"total": (time.perf_counter() - started) * 1000}, image)
            self.messages.put(("analysis", (token, result, image, path), None))
        threading.Thread(target=work, daemon=True).start()

    def preview_image(self, kind):
        if kind == "original": return self.image
        if self.result is not None and self.result.statut == "analysee":
            return P.render(self.result, show_ids=self.show_ids.get())
        return None

    def draw_preview(self, canvas, kind):
        if not canvas.winfo_exists(): return
        canvas.delete("all")
        img = self.preview_image(kind)
        w, h = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
        if img is None:
            canvas.create_text(w/2, h/2, text="Sélectionnez une image" if kind == "original" else "Le résultat apparaîtra ici",
                               fill=MUTED, font=(FONT, 11))
            return
        scale = min(w/img.shape[1], h/img.shape[0])
        resized = cv2.resize(img, (max(1, int(img.shape[1]*scale)), max(1, int(img.shape[0]*scale))), interpolation=cv2.INTER_AREA)
        photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)))
        canvas.image = photo
        canvas.create_image(w/2, h/2, image=photo)

    def refresh_previews(self):
        for canvas, kind in getattr(self, "preview_canvases", []):
            self.draw_preview(canvas, kind)

    def open_zoom(self, kind):
        img = self.preview_image(kind)
        if img is None: return
        win = ctk.CTkToplevel(self); win.title("Agrandissement · " + kind); win.geometry("1100x720")
        bar = ctk.CTkFrame(win, fg_color=SIDE); bar.pack(fill="x")
        canvas = Canvas(win, bg=BG, highlightthickness=0, scrollregion=(0, 0, img.shape[1], img.shape[0]))
        canvas.pack(fill="both", expand=True)
        state = {"scale": .8}
        def redraw(factor=1):
            state["scale"] = max(.25, min(3., state["scale"] * factor))
            w, h = int(img.shape[1]*state["scale"]), int(img.shape[0]*state["scale"])
            photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(cv2.resize(img, (w,h)), cv2.COLOR_BGR2RGB)))
            canvas.image = photo; canvas.delete("all"); canvas.create_image(0, 0, image=photo, anchor="nw")
            canvas.configure(scrollregion=(0, 0, w, h))
        self.button(bar, "−", lambda: redraw(.8), secondary=True, width=55).pack(side="left", padx=5, pady=5)
        self.button(bar, "+", lambda: redraw(1.25), secondary=True, width=55).pack(side="left", padx=5, pady=5)
        self.label(bar, "Glisser l’image pour se déplacer", 11, MUTED).pack(side="left", padx=15)
        canvas.bind("<ButtonPress-1>", lambda e: canvas.scan_mark(e.x, e.y))
        canvas.bind("<B1-Motion>", lambda e: canvas.scan_dragto(e.x, e.y, gain=1))
        redraw()

    def history_page(self, body):
        self.label(body, "Les analyses sont enregistrées localement sur cet ordinateur.", 13, MUTED).grid(row=0, column=0, sticky="w", pady=(0, 14))
        if not self.history:
            panel = self.card(body); panel.grid(row=1, column=0, sticky="ew")
            self.label(panel, "Aucune analyse enregistrée", 16, TEXT, "bold").pack(pady=(30, 5))
            self.label(panel, "Vos prochaines analyses apparaîtront ici.", 12, MUTED).pack(pady=(0, 30))
            return
        for i, record in enumerate(self.history):
            card = self.card(body); card.grid(row=i+1, column=0, sticky="ew", pady=(0, 8))
            thumb = record.get("miniature", "")
            if thumb and Path(thumb).name == thumb and (HISTORY_DIR / thumb).is_file():
                pil = Image.open(HISTORY_DIR / thumb).convert("RGB")
                photo = ctk.CTkImage(pil, size=(100, 57))
                lbl = ctk.CTkLabel(card, text="", image=photo); lbl.image_ref = photo
                lbl.pack(side="left", padx=14, pady=10)
            info = ctk.CTkFrame(card, fg_color="transparent"); info.pack(side="left", fill="x", expand=True, pady=10)
            c = record.get("comptes") or {}
            self.label(info, Path(record.get("source", "Image")).name, 13, TEXT, "bold").pack(anchor="w")
            status = "Terminée" if record.get("statut") == "analysee" else "Refusée / erreur"
            rate = c.get("taux_occupation")
            details = f"{record.get('date', '')}  ·  {status}  ·  {record.get('temps_ms', 0)/1000:.2f} s"
            if c: details += f"  ·  {c['libre']} libres  /  {c['occupee']} occupées  ·  {'—' if rate is None else f'{100*rate:.1f} %'}"
            self.label(info, details, 11, MUTED).pack(anchor="w", pady=(3, 0))
            self.button(card, "EXPORTER", lambda r=record: self.export_history(r), secondary=True, width=95).pack(side="right", padx=10)
            self.button(card, "CONSULTER", lambda r=record: self.view_history(r), secondary=True, width=105).pack(side="right")

    def view_history(self, record):
        win = ctk.CTkToplevel(self); win.title("Détail de l'analyse"); win.geometry("900x650"); win.configure(fg_color=BG)
        self.label(win, f"{record.get('date', '')}  ·  {record.get('statut', '')}", 16, TEXT, "bold").pack(anchor="w", padx=20, pady=12)
        self.label(win, record.get("message", ""), 12, MUTED, wraplength=800).pack(anchor="w", padx=20)
        name = record.get("image_resultat") or record.get("miniature")
        if name and Path(name).name == name and (HISTORY_DIR / name).exists():
            pil = Image.open(HISTORY_DIR / name).convert("RGB"); pil.thumbnail((840, 470))
            photo = ctk.CTkImage(pil, size=pil.size)
            lbl = ctk.CTkLabel(win, image=photo, text=""); lbl.image_ref = photo; lbl.pack(pady=15)
        c = record.get("comptes") or {}
        if c: self.label(win, f"{c['libre']} libres · {c['occupee']} occupées · {c['incertaine']} incertaines", 14, TEXT).pack()
        self.button(win, "EXPORTER CETTE ANALYSE", lambda: self.export_history(record), width=230).pack(pady=14)

    def export_history(self, record):
        name = filedialog.asksaveasfilename(title="Exporter l'analyse", defaultextension=".zip", filetypes=[("Archive ZIP", "*.zip")], initialfile="smartparking_" + record.get("id", "analyse") + ".zip")
        if name:
            try:
                export_record(record, Path(name)); messagebox.showinfo("Export terminé", "L'analyse a été exportée.")
            except Exception as exc: messagebox.showerror("Export impossible", str(exc))

    def performance_page(self, body):
        data = performance_data()
        if not data:
            self.label(body, "Rapport de performance indisponible.", 14, YELLOW).grid(row=0, column=0, sticky="w")
            return
        metrics = data["classification"]
        cards = ctk.CTkFrame(body, fg_color="transparent"); cards.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        for i in range(4): cards.grid_columnconfigure(i, weight=1, uniform="metric")
        for i, (title, value) in enumerate((("Accuracy", metrics["accuracy"]), ("Précision macro", metrics["macro avg"]["precision"]),
                                             ("Rappel macro", metrics["macro avg"]["recall"]), ("F1 macro", metrics["macro avg"]["f1-score"]))):
            self.stat_card(cards, title, f"{value*100:.1f} %", "images acceptées", TEAL if i == 0 else TEXT).grid(row=0, column=i, sticky="nsew", padx=(0, 8))
        note = self.card(body); note.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        self.label(note, "PÉRIMÈTRE DE L'ÉVALUATION", 10, TEAL, "bold").pack(anchor="w", padx=18, pady=(12, 2))
        self.label(note, data.get("perimetre", ""), 12, MUTED, wraplength=950, justify="left").pack(anchor="w", padx=18, pady=(0, 12))
        section = ctk.CTkFrame(body, fg_color="transparent"); section.grid(row=2, column=0, sticky="ew")
        section.grid_columnconfigure(0, weight=1); section.grid_columnconfigure(1, weight=1)
        matrix = self.card(section); matrix.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.label(matrix, "Matrice de confusion", 16, TEXT, "bold").pack(anchor="w", padx=18, pady=(14, 5))
        m = data["matrice"]
        self.label(matrix, f"                              Prédit libre     Prédit occupé\nRéel libre                        {m[0][0]:>4}                    {m[0][1]:>4}\nRéel occupé                  {m[1][0]:>4}                    {m[1][1]:>4}", 12, MUTED, justify="left").pack(anchor="w", padx=18, pady=(0, 16))
        desc = self.card(section); desc.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self.label(desc, "Descripteurs : étude historique", 16, TEXT, "bold").pack(anchor="w", padx=18, pady=(14, 3))
        for item, name in zip(descriptor_data(), ("HOG seul", "LBP seul", "HOG + LBP")):
            self.label(desc, f"{name:<16}  {item['accuracy']:.2f} %  accuracy", 12, MUTED).pack(anchor="w", padx=18)
        self.label(desc, "Validation historique sur vignettes ; protocole différent d'UFPR04.", 10, YELLOW, wraplength=370, justify="left").pack(anchor="w", padx=18, pady=(8, 14))
        pipe = self.card(body); pipe.grid(row=3, column=0, sticky="ew", pady=12)
        self.label(pipe, "PIPELINE DE VISION", 11, TEAL, "bold").pack(anchor="w", padx=18, pady=(14, 3))
        self.label(pipe, "Image  →  Contrôle caméra  →  Polygones  →  HOG + LBP  →  SVM  →  Occupation", 14, TEXT, "bold", wraplength=900).pack(anchor="w", padx=18, pady=(0, 16))

    def about_page(self, body):
        hero = self.card(body); hero.grid(row=0, column=0, sticky="ew")
        self.label(hero, "SMARTPARKING AI", 24, TEAL, "bold").pack(anchor="w", padx=24, pady=(24, 4))
        self.label(hero, "EMSI  ·  Vision Artificielle  ·  5e année IA & Data Science", 14, TEXT, "bold").pack(anchor="w", padx=24)
        self.label(hero, "Yasser   /   Aya   /   Malak", 14, MUTED).pack(anchor="w", padx=24, pady=(8, 18))
        self.label(hero, "Une application locale de supervision qui analyse une image de caméra fixe et estime l'occupation des places configurées. La zone surveillée UFPR04 comprend 28 places centrales ; le reste de l'image n'est pas analysé.",
                   13, MUTED, justify="left", wraplength=900).pack(anchor="w", padx=24, pady=(0, 24))
        for i, (title, text) in enumerate((("TECHNOLOGIES", "Python  ·  OpenCV  ·  HOG  ·  LBP  ·  SVM  ·  PKLot  ·  CustomTkinter"),
                                           ("ARCHITECTURE", "Image → validation et recalage → extraction des places → descripteurs → classification → visualisation"),
                                           ("DONNÉES", "PKLot, Almeida et al. (2015), licence CC BY 4.0. Les résultats restent soumis au contrôle de cadrage.")), start=1):
            card = self.card(body); card.grid(row=i, column=0, sticky="ew", pady=(12, 0))
            self.label(card, title, 10, TEAL, "bold").pack(anchor="w", padx=20, pady=(15, 4))
            self.label(card, text, 13, TEXT, wraplength=950, justify="left").pack(anchor="w", padx=20, pady=(0, 16))

    def advanced(self):
        try:
            subprocess.Popen([sys.executable, "-c", "from smartparking.app_smartparking import run_app; run_app()"], cwd=str(ROOT))
        except OSError as exc:
            messagebox.showerror("Modes avancés indisponibles", str(exc))


def main():
    ctk.set_appearance_mode("dark")
    app = SmartParkingApp()
    app.mainloop()


if __name__ == "__main__":
    main()
