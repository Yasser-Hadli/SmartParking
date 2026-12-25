"""Construction de configs/parking_complet.json : toutes les places visibles de la vue de référence.

Point de départ : configs/parking_v2_ajuste.json (les 100 places du protocole, recalées au sol).
Ces 100 polygones sont recopiés tels quels, avec leurs identifiants P001…P100.
Les places ajoutées reçoivent P101, P102… (rangée par rangée, de haut en bas puis de gauche à droite).

Aucune annotation n'existe pour les places ajoutées : PKLot n'annote que ces 100 places sur cette vue,
et les vignettes Train/Valid viennent de plusieurs caméras (leurs boîtes ne tombent pas sur cette vue).
La construction est donc géométrique, sur l'image de référence seule :

1. Bandes de rangée : pour les rangées existantes, la bande est celle des boîtes v1 (comme dans
   config_v2), prolongée vers les bords. Pour les rangées nouvelles, les bords haut et bas sont des
   droites RELEVÉES À LA MAIN sur l'image de référence (constante NEW_ROWS ci-dessous).
2. Lignes de peinture : même top-hat, même point de fuite et même détection que config_v2.
3. Places : chaque intervalle entre deux lignes consécutives devient un polygone à 4 sommets, si sa
   largeur est plausible (0,6 à 1,6 fois l'écart médian de la rangée) et s'il ne recouvre pas une place
   déjà présente (IoU < 0,15, le critère utilisé pour compter les chevauchements v1).
   Une place coupée par le bord de l'image est écartée.

Aucune annotation COCO n'est lue. Les polygones ajoutés sont une estimation à valider par un humain,
et le modèle n'a jamais vu de place de ces rangées (voir docs/AMELIORATIONS_V2.md, §10).

    python -m smartparking.config_complet --output configs/parking_complet.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from smartparking import config_v2 as cv2cfg
from smartparking.localization import load_config, parse_config

ROOT = Path(__file__).resolve().parents[1]
V2_CONFIG = ROOT / "configs" / "parking_v2_ajuste.json"
COMPLET_CONFIG = ROOT / "configs" / "parking_complet.json"

IOU_MAX = 0.15
WIDTH_RANGE = (0.6, 1.6)

# Rangées absentes de la v1, de haut en bas. Bords relevés à la main sur l'image de référence
# (2012-10-12 06:57:32) : chaque bord est une droite passant par deux points (x, y) ; [x0, x1] est
# l'étendue horizontale de la rangée ; w est l'écart approximatif entre deux lignes de peinture.
# La rangée tout en haut (au-dessus de la première bande d'herbe) est coupée par le bord de
# l'image : elle n'est pas ajoutée.
NEW_ROWS: list[dict[str, Any]] = [
    dict(nom="sous la 1re bande d'herbe", top=((100, 39), (540, 14)), bottom=((100, 54), (540, 28)), x0=95, x1=548, w=15),
    dict(nom="au-dessus de la 2e bande d'herbe", top=((100, 75), (490, 57)), bottom=((100, 96), (490, 77)), x0=62, x1=500, w=17),
    dict(nom="sous la 2e bande d'herbe", top=((100, 102), (490, 86)), bottom=((100, 119), (490, 103)), x0=58, x1=505, w=17),
    dict(nom="au-dessus de la 3e bande d'herbe", top=((100, 152), (500, 139)), bottom=((100, 170), (500, 161)), x0=30, x1=512, w=18),
]

# Rangées v1 (indices de config_v2.group_rows, de haut en bas) prolongées vers les bords de l'image.
EXTENSIONS: dict[int, tuple[int, int]] = {
    0: (10, None),     # sous la 3e bande d'herbe : partie gauche
    1: (0, None),      # au-dessus de la 4e bande : partie gauche
    2: (0, None),      # sous la 4e bande : partie gauche
    3: (0, None),      # au-dessus de la pelouse : partie gauche
    4: (None, 548),    # rangée pavée : partie droite (en partie masquée par les arbres)
}


def _line(p, q) -> np.ndarray:
    (xa, ya), (xb, yb) = p, q
    return np.polyfit([xa, xb], [ya, yb], 1)


def _new_row(spec) -> dict[str, Any]:
    top, bottom = _line(*spec["top"]), _line(*spec["bottom"])
    xm = (spec["x0"] + spec["x1"]) / 2
    return dict(regions=[], top=top, bottom=bottom, x0=spec["x0"], x1=spec["x1"],
                h=float(np.polyval(bottom, xm) - np.polyval(top, xm)), w=float(spec["w"]), nom=spec["nom"])


def _polygon(lines, j, yc, xv, yv, row, W, H) -> list[list[int]] | None:
    """Quadrilatère de la place j, ou None s'il sort de l'image (place coupée par le bord)."""
    tl = cv2cfg._on_line(lines[j], yc, xv, yv, row["top"])
    tr = cv2cfg._on_line(lines[j + 1], yc, xv, yv, row["top"])
    br = cv2cfg._on_line(lines[j + 1], yc, xv, yv, row["bottom"])
    bl = cv2cfg._on_line(lines[j], yc, xv, yv, row["bottom"])
    pts = [[int(round(x)), int(round(y))] for x, y in (tl, tr, br, bl)]
    if any(not (0 <= x < W and 0 <= y < H) for x, y in pts):
        return None
    return pts


def _mask(points, W, H) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.array(points, np.int32)], 1)
    return m.astype(bool)


def _max_iou(mask, others) -> float:
    best = 0.0
    for o in others:
        inter = np.logical_and(mask, o).sum()
        if inter:
            best = max(best, float(inter / np.logical_or(mask, o).sum()))
    return best


def build_complete_config(reference_bgr: np.ndarray, v1_config, v2_config) -> tuple[dict[str, Any], dict[str, Any]]:
    """(JSON de la configuration complète, rapport de construction)."""
    W, H = v2_config.width, v2_config.height
    th = cv2cfg.white_tophat(reference_bgr)
    v1_rows = cv2cfg.group_rows(v1_config.regions)
    xv, yv, _ = cv2cfg.vanishing_point(cv2cfg.local_shears(th, v1_rows))

    kept = [dict(id=r.id, type="polygon", points=[list(map(int, p)) for p in r.polygon]) for r in v2_config.regions]
    masks = [_mask(r["points"], W, H) for r in kept]

    rows: list[tuple[str, dict[str, Any]]] = [(spec["nom"], _new_row(spec)) for spec in NEW_ROWS]
    for i, (x0, x1) in EXTENSIONS.items():
        row = dict(v1_rows[i])
        row["x0"] = row["x0"] if x0 is None else x0
        row["x1"] = row["x1"] if x1 is None else x1
        rows.append((f"rangée v1 n°{i} prolongée", row))

    added, report_rows = [], []
    for name, row in rows:
        lines, yc = cv2cfg.detect_lines(th, row, xv, yv)
        gaps = np.diff(lines)
        med = float(np.median(gaps)) if len(gaps) else 0.0
        n_new, rejected = 0, dict(largeur=0, hors_image=0, recouvrement=0)
        for j in range(len(lines) - 1):
            if not WIDTH_RANGE[0] * med <= gaps[j] <= WIDTH_RANGE[1] * med:
                rejected["largeur"] += 1
                continue
            pts = _polygon(lines, j, yc, xv, yv, row, W, H)
            if pts is None:
                rejected["hors_image"] += 1
                continue
            m = _mask(pts, W, H)
            if not m.any() or _max_iou(m, masks) >= IOU_MAX:
                rejected["recouvrement"] += 1
                continue
            masks.append(m)
            added.append(pts)
            n_new += 1
        # Contrôle : inclinaison mesurée localement dans la rangée vs inclinaison imposée par le point de fuite.
        shears = cv2cfg.local_shears(th, [row])
        ecart_k = [abs(k - (xv - x) / (y - yv)) for x, y, k in shears] if shears else []
        report_rows.append(dict(rangee=name, lignes_detectees=int(len(lines)), ecart_median_px=round(med, 1),
                                places_ajoutees=n_new, rejets=rejected,
                                ecart_inclinaison_median=round(float(np.median(ecart_k)), 3) if ecart_k else None))

    start = len(kept) + 1
    for n, pts in enumerate(added):
        kept.append(dict(id=f"P{start + n:03d}", type="polygon", points=pts))
    config = dict(
        reference=dict(camera_id=v2_config.camera_id, image=v2_config.reference_image, width=W, height=H),
        description=("Configuration complete : les 100 places de parking_v2_ajuste.json (P001-P100, inchangees) "
                     "et les places visibles hors protocole (P101 et suivantes), estimees automatiquement sur "
                     "l'image de reference. Hors protocole : aucune verite terrain, a valider par un humain."),
        regions=kept,
    )
    parse_config(config)
    report = dict(point_de_fuite=[round(xv, 1), round(yv, 1)], places_protocole=start - 1,
                  places_ajoutees=len(added), total=len(kept), rangees=report_rows)
    return config, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--v1", type=Path, default=cv2cfg.V1_CONFIG)
    ap.add_argument("--v2", type=Path, default=V2_CONFIG)
    ap.add_argument("--output", type=Path, default=COMPLET_CONFIG)
    args = ap.parse_args(argv)
    if args.output.resolve() in (args.v1.resolve(), args.v2.resolve()):
        raise ValueError("Les configurations v1 et v2 ne doivent pas être écrasées.")
    v1, v2 = load_config(args.v1), load_config(args.v2)
    path = ROOT / "demo_images" / v2.reference_image
    reference = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    config, report = build_complete_config(reference, v1, v2)
    args.output.write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    report["paires_iou_0_15"] = len(cv2cfg.polygon_iou_pairs(load_config(args.output)))
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
