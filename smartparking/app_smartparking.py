"""Application SmartParking V3 : page d'accueil + analyse complète des 256 places.

Lancement : double-clic sur SmartParking.bat, ou
    .\\.venv\\Scripts\\python.exe -m smartparking.app_smartparking

L'interface n'invente rien : tous les nombres affichés viennent de pipeline_v3.analyse() et de
models/v3/model_info.json. Une image refusée (format, qualité, cadrage) n'affiche AUCUNE prédiction.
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
from smartparking.app_demo import COL, bgr_to_png_b64, display_name, fit_size, fr_number, read_image

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "demo_images" / "v3"
ARTIFACTS = ROOT / "artifacts"
SUFFIXES = (".jpg", ".jpeg", ".png")
log = logging.getLogger("smartparking.app")

COL = dict(COL, uncertain="#F2B84B", unreliable="#7C8796")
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


def save_result(result: P.Analyse, png_path: Path, source: str | None) -> Path:
    png_path = Path(png_path)
    for protected in ("data", "demo_images", "models", "configs", "annotations"):
        if (ROOT / protected) in png_path.resolve().parents:
            raise ValueError(f"Enregistrement refusé dans le dossier protégé « {protected} ».")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", P.render(result, show_ids=True))
    if not ok:
        raise ValueError("Encodage PNG impossible.")
    png_path.write_bytes(buf.tobytes())
    js = png_path.with_suffix(".json")
    js.write_text(json.dumps(P.report(result, source), ensure_ascii=False, indent=1, default=float) + "\n",
                  encoding="utf-8")
    return js


# ============================================================== interface
def run_app() -> None:  # pragma: no cover - boucle graphique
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
            self.demos = list_demo_images()
            self.path: Path | None = None
            self.image: np.ndarray | None = None
            self.result: P.Analyse | None = None
            self.selected: str | None = None
            self.token, self.busy = 0, False
            self.queue: "queue.Queue" = queue.Queue()
            self.show_ids = tk.BooleanVar(value=False)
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
            self.label(wrap, "À partir d'une seule image de la caméra fixe du parking, SmartParking vérifie l'image, "
                             "localise les 256 places, puis indique pour chacune si elle est libre, occupée ou "
                             "incertaine.", self.f_body, COL["muted"], wraplength=S(820)).pack(anchor="w")
            steps = tk.Frame(wrap, bg=COL["bg"])
            steps.pack(anchor="w", pady=S(22), fill="x")
            for i, (t, d) in enumerate((
                    ("1  Contrôle de l'image", "Format, luminosité, netteté et cadrage de la caméra : une image "
                                               "inexploitable est refusée, jamais analysée en silence."),
                    ("2  Localisation des places", "100 places vérifiées (XML officiels) et des places estimées "
                                                   "par contrôle automatique ; les autres restent signalées."),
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
            self.home_status_text = self.label(self.home_status.inner, "", self.f_small, COL["muted"], wraplength=S(820))
            self.home_status_text.pack(anchor="w", pady=(S(4), 0))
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
            self.label(head, "  analyse des 256 places", self.f_small, COL["muted"]).pack(side="left", pady=(S(6), 0))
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
            self.progress = ttk.Progressbar(left, mode="indeterminate", style="Busy.Horizontal.TProgressbar")
            self.banner = Card(left, self, pad=12)
            self.banner.grid(row=2, column=0, sticky="ew", pady=(S(10), 0))
            self.banner_title = self.label(self.banner.inner, "Choisissez une image puis lancez l'analyse.", self.f_h2)
            self.banner_title.pack(anchor="w")
            self.banner_text = self.label(self.banner.inner, "", self.f_small, COL["muted"], wraplength=S(900))
            self.banner_text.pack(anchor="w")
            self.hover_line = self.label(left, "", self.f_small, COL["muted"])
            self.hover_line.grid(row=3, column=0, sticky="w", pady=(S(6), 0))
            legend = tk.Frame(left, bg=COL["bg"])
            legend.grid(row=4, column=0, sticky="w", pady=(S(4), 0))
            for col, txt in ((COL["free"], "Libre"), (COL["occupied"], "Occupée"), (COL["uncertain"], "Incertaine"),
                             (COL["unreliable"], "Non analysée (géométrie non fiable)")):
                tk.Label(legend, text="■", fg=col, bg=COL["bg"], font=self.f_body).pack(side="left")
                self.label(legend, txt + "    ", self.f_small, COL["muted"]).pack(side="left")
            self.label(legend, "Trait plein = géométrie vérifiée · pointillés = géométrie estimée", self.f_small,
                       COL["muted"]).pack(side="left")
            # colonne droite
            right = tk.Frame(body, bg=COL["bg"])
            right.grid(row=0, column=1, sticky="nsew")
            right.columnconfigure((0, 1), weight=1, uniform="c")
            self.cards = {}
            for i, (key, title, color) in enumerate((("libres", "PLACES LIBRES", COL["free"]),
                                                     ("occupees", "PLACES OCCUPÉES", COL["occupied"]),
                                                     ("incertaines", "INCERTAINES", COL["uncertain"]),
                                                     ("non_fiables", "NON ANALYSÉES", COL["unreliable"]))):
                c = Card(right, self, pad=12)
                c.grid(row=i // 2, column=i % 2, sticky="nsew", padx=(0 if i % 2 == 0 else S(6), 0 if i % 2 else S(6)),
                       pady=(0, S(10)))
                self.label(c.inner, title, self.f_label, COL["muted"]).pack(anchor="w")
                v = self.label(c.inner, "—", self.f_big, color)
                v.pack(anchor="w")
                self.cards[key] = v
                c.configure(height=S(92))
            occ = Card(right, self, pad=12)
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
            det = Card(right, self, pad=12)
            det.grid(row=3, column=0, columnspan=2, sticky="nsew")
            right.rowconfigure(3, weight=1)
            self.label(det.inner, "DÉTAIL D'UNE PLACE", self.f_label, COL["muted"]).pack(anchor="w")
            self.detail_img = tk.Label(det.inner, bg=COL["card"])
            self.detail_img.pack(anchor="w", pady=(S(6), S(6)))
            self.detail = self.label(det.inner, "Cliquez sur une place de l'image.", self.f_small, COL["muted"],
                                     wraplength=S(320))
            self.detail.pack(anchor="w")
            self.model_line = self.label(m, "", self.f_small, COL["muted"])
            self.model_line.grid(row=3, column=0, sticky="w", padx=S(22), pady=(0, S(10)))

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
            if self.model is None:
                self.home_status_title.configure(text="MODÈLE INDISPONIBLE", fg=COL["occupied"])
                self.home_status_text.configure(text=self.error + "\nVoir docs/V3_INSTALLATION_ET_UTILISATION.md.")
                self.home_status.set_outline(COL["occupied"])
                self.status_chip.configure(text="● MODÈLE INDISPONIBLE", fg=COL["occupied"])
                self.b_analyse.set_enabled(False)
            else:
                i = self.model.info
                per = i["perimetre"]
                v = i["validation_p001_p100"]["au_seuil"]
                self.home_status_title.configure(text="SYSTÈME PRÊT", fg=COL["free"])
                self.home_status_text.configure(text=(
                    f"Modèle V3 « {i['variante']['nom']} » (SVM linéaire, C = {i['variante']['C']:g}) · "
                    f"{per['verifiee']} places vérifiées, {per['estimee']} estimées, {per['non_fiable']} non fiables · "
                    f"exactitude Validation (P001–P100) {pct(v['accuracy'])} · test final : "
                    f"{'non encore évalué' if isinstance(i.get('test'), str) else 'voir rapport'}."))
                self.home_status.set_outline(COL["free"])
                self.status_chip.configure(text="● SYSTÈME PRÊT", fg=COL["free"])
                self.model_line.configure(text=(
                    f"Modèle V3 · {i['variante']['nom']} · C={i['variante']['C']:g} · seuil {i['incertitude']['seuil']:+.2f}"
                    f" · marge ±{i['incertitude']['marge']:.2f} · aucune annotation n'est lue pendant l'analyse"))
                for b in (self.b_start, self.b_home_import):
                    b.set_enabled(True)
            self.home_status.after(20, self.home_status.fit)
            self.update_buttons()

        def update_buttons(self):
            self.b_analyse.set_enabled(self.model is not None and self.image is not None and not self.busy)
            self.b_save.set_enabled(self.result is not None and self.result.statut == "analysee" and not self.busy)
            self.b_import.set_enabled(not self.busy)

        # ------------------------------------------------------------ image
        def set_image(self, path: Path, image: np.ndarray):
            self.token += 1                # tout résultat en cours devient périmé
            self.path, self.image, self.result, self.selected = path, image, None, None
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
                self.path, self.image, self.result = Path(f), None, None
                self.reset_panels("IMAGE REFUSÉE — FICHIER ILLISIBLE", str(exc), COL["occupied"])
                self.redraw()
                self.update_buttons()

        def mode_changed(self):
            if self.result is not None:
                self.token += 1
                self.result, self.selected = None, None
                self.reset_panels("Mode modifié : relancez l'analyse.", "Le résultat précédent a été effacé.")
                self.redraw()
                self.update_buttons()

        # ------------------------------------------------------------ analyse
        def start_analysis(self):
            if self.model is None or self.image is None or self.busy:
                return
            self.token += 1
            token, image, diag = self.token, self.image, self.diagnostic.get()
            self.result, self.selected, self.busy = None, None, True
            self.reset_panels("ANALYSE EN COURS…", "Contrôle de l'image, cadrage, extraction des places et classification.")
            self.progress.grid(row=1, column=0, sticky="ew", pady=(self.S(6), 0))
            self.progress.start(12)
            self.update_buttons()

            def work():
                try:
                    res = P.analyse(image, self.model, contourner_cadrage=diag)
                    self.queue.put((token, res, None))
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
            if token != self.token:            # résultat périmé (image ou mode changés entre-temps)
                if self.busy:
                    self.root.after(60, self.poll)
                return
            self.busy = False
            self.progress.stop()
            self.progress.grid_forget()
            if err:
                self.reset_panels("ERREUR PENDANT L'ANALYSE", err, COL["occupied"])
            else:
                self.result = res
                self.show_result()
            self.redraw()
            self.update_buttons()

        def reset_panels(self, title, text, color=None):
            for v in self.cards.values():
                v.configure(text="—")
            self.rate.configure(text="—")
            self.breakdown.configure(text="")
            self.time_label.configure(text="")
            self.rate_bar.delete("all")
            self.banner_title.configure(text=title, fg=color or COL["text"])
            self.banner_text.configure(text=text)
            self.banner.set_outline(color or COL["border"])
            self.banner.after(10, self.banner.fit)
            self.detail.configure(text="Cliquez sur une place de l'image.")
            self.detail_img.configure(image="")
            self.hover_line.configure(text="")

        def show_result(self):
            r = self.result
            s = summary(r)
            if r.statut != "analysee":
                self.reset_panels(ETAPE_FR.get(r.etape_refus, "IMAGE REFUSÉE"),
                                  r.message + "\nAucune prédiction n'est affichée pour cette image.", COL["occupied"])
                self.time_label.configure(text=f"ANALYSE {s['temps']}")
                return
            for k in ("libres", "occupees", "incertaines", "non_fiables"):
                self.cards[k].configure(text=s[k])
            self.rate.configure(text=s["taux"])
            self.time_label.configure(text=f"ANALYSE {s['temps']}")
            self.draw_rate(s["taux_valeur"])
            ve, es = s["verifiees"], s["estimees"]
            self.breakdown.configure(text=(
                f"Vérifiées ({ve['total']}) : {ve['libre']} libres · {ve['occupee']} occupées · {ve['incertaine']} incertaines\n"
                f"Estimées ({es['total']}) : {es['libre']} libres · {es['occupee']} occupées · {es['incertaine']} incertaines\n"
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
            self.banner_title.configure(text=title, fg=col)
            self.banner_text.configure(text=txt)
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
            c = self.canvas
            c.delete("all")
            cw, ch = c.winfo_width(), c.winfo_height()
            if cw < 10 or ch < 10:
                return
            if self.result is not None and self.result.statut == "analysee":
                img = P.render(self.result, show_ids=self.show_ids.get(), highlight=self.selected)
            elif self.image is not None:
                img = self.image
            else:
                c.create_text(cw / 2, ch / 2, text="Aucune image", fill=COL["muted"], font=self.f_body)
                return
            w, h = fit_size(img.shape[1], img.shape[0], cw - 4, ch - 4)
            self.view = (img.shape[1] / w, (cw - w) / 2, (ch - h) / 2)
            self.photo = tk.PhotoImage(data=bgr_to_png_b64(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)))
            c.create_image(cw / 2, ch / 2, image=self.photo)

        def _place_at(self, e):
            if self.result is None or self.result.statut != "analysee" or not hasattr(self, "view"):
                return None
            k, ox, oy = self.view
            return P.place_at(self.result, (e.x - ox) * k, (e.y - oy) * k)

        def hover(self, e):
            p = self._place_at(e)
            if p is None:
                self.hover_line.configure(text="")
                return
            fiab = dict(verifiee="vérifiée", estimee="estimée", non_fiable="non fiable")[p.fiabilite]
            sc = "" if p.score is None else f" • score SVM {p.score:+.2f}"
            self.hover_line.configure(text=f"Place {p.id} • {ETAT_FR[p.etat]} • géométrie {fiab}{sc}")

        def click(self, e):
            p = self._place_at(e)
            if p is None:
                return
            self.selected = p.id
            self.detail.configure(text="\n".join(f"{a} : {b}" for a, b in place_lines(p, self.model.info)), fg=COL["text"])
            if p.vignette is not None:
                big = cv2.resize(p.vignette, (self.S(144), self.S(144)), interpolation=cv2.INTER_NEAREST)
                self.detail_photo = tk.PhotoImage(data=bgr_to_png_b64(big))
                self.detail_img.configure(image=self.detail_photo)
            else:
                self.detail_img.configure(image="")
            self.redraw()

        def save(self):
            if self.result is None or self.result.statut != "analysee":
                return
            ARTIFACTS.mkdir(exist_ok=True)
            name = f"smartparking_{(self.path.stem if self.path else 'image')[:40]}_{datetime.now():%Y%m%d_%H%M%S}.png"
            f = filedialog.asksaveasfilename(title="Enregistrer le résultat", initialdir=str(ARTIFACTS),
                                             initialfile=name, defaultextension=".png", filetypes=[("PNG", "*.png")])
            if not f:
                return
            try:
                js = save_result(self.result, Path(f), str(self.path) if self.path else None)
                self.hover_line.configure(text=f"Enregistré : {Path(f).name} et {js.name}")
            except Exception as exc:
                self.banner_text.configure(text=f"Enregistrement impossible : {exc}")

    root = tk.Tk()
    App(root)
    root.mainloop()


def main() -> None:  # pragma: no cover - point d'entrée graphique
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s : %(message)s")
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    run_app()


if __name__ == "__main__":
    main()
