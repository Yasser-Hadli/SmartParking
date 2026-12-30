"""Construction de configs/parking_v2_ajuste.json : places recalées sur les marquages au sol.

configs/parking_auto.json (v1, 100 boîtes COCO de l'image de référence) n'est pas modifié.
Chaque place v1 est redessinée en polygone à 4 sommets entre ses deux lignes de peinture.
L'estimation utilise UNIQUEMENT l'image de référence et la configuration v1 :
aucune annotation COCO n'est lue ici.

1. Rangées : les 100 boîtes v1 sont regroupées par hauteur. Les bords haut et bas de chaque
   rangée sont des droites ajustées sur les boîtes : l'étendue le long de la place est donc celle de la v1.
2. Lignes de peinture : un top-hat horizontal fait ressortir les traits blancs fins. Leur
   inclinaison locale est mesurée par tronçon, puis un point de fuite commun est estimé par
   moindres carrés, car les séparations de places sont parallèles au sol.
3. Positions des lignes : l'image de chaque rangée est projetée le long des droites issues du
   point de fuite. Les pics du profil obtenu sont les lignes de séparation.
4. Polygones : chaque boîte v1 garde son identifiant et devient le quadrilatère compris entre
   les deux lignes qui encadrent son centre.

Les polygones sont une estimation automatique, pas une vérité terrain : ils doivent être validés
par un humain (voir docs/AMELIORATIONS_V2.md).

    python -m smartparking.config_v2 --output configs/parking_v2_ajuste.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from smartparking.localization import load_config, parse_config

ROOT = Path(__file__).resolve().parents[1]
V1_CONFIG = ROOT / "configs" / "parking_auto.json"
V2_CONFIG = ROOT / "configs" / "parking_v2_ajuste.json"

ROW_GAP_PX = 12           # écart vertical minimal entre centres de deux rangées
BAND = 0.38               # demi-hauteur de bande analysée, en fraction de la hauteur de rangée
SHEAR_GRID = np.round(np.arange(-0.60, 0.81, 0.01), 2)
SEGMENT, STEP = 80, 40    # tronçons de mesure de l'inclinaison (px)


def white_tophat(reference_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1)))


def group_rows(regions) -> list[dict[str, Any]]:
    regs = sorted(regions, key=lambda r: (r.bbox[1] + r.bbox[3]) / 2)
    rows, cur = [], [regs[0]]
    for r in regs[1:]:
        if (r.bbox[1] + r.bbox[3]) / 2 - (cur[-1].bbox[1] + cur[-1].bbox[3]) / 2 > ROW_GAP_PX:
            rows.append(cur)
            cur = [r]
        else:
            cur.append(r)
    rows.append(cur)
    out = []
    for row in rows:
        cx = np.array([(r.bbox[0] + r.bbox[2]) / 2 for r in row])
        out.append(dict(
            regions=row,
            top=np.polyfit(cx, [r.bbox[1] for r in row], 1), bottom=np.polyfit(cx, [r.bbox[3] for r in row], 1),
            x0=min(r.bbox[0] for r in row), x1=max(r.bbox[2] for r in row),
            h=float(np.median([r.bbox[3] - r.bbox[1] for r in row])),
            w=float(np.median([r.bbox[2] - r.bbox[0] for r in row])),
        ))
    return out


def _ymid(row, x):
    return (np.polyval(row["top"], x) + np.polyval(row["bottom"], x)) / 2


def _band(row, xs):
    """Coordonnées (x, y, y_milieu) des pixels de la bande centrale de la rangée pour les colonnes xs."""
    offs = np.arange(int(-BAND * row["h"]), int(BAND * row["h"]))
    ym = _ymid(row, xs.astype(float))
    X = np.repeat(xs, len(offs))
    Ym = np.repeat(ym, len(offs))
    Y = np.round(Ym + np.tile(offs, len(xs))).astype(int)
    return X, Y, Ym


def local_shears(th: np.ndarray, rows) -> list[tuple[float, float, float]]:
    """(x, y, k) par tronçon : k tel que x + k (y - y_milieu) est constant le long d'une ligne."""
    out = []
    for row in rows:
        for a in range(row["x0"], row["x1"], STEP):
            b = min(row["x1"], a + SEGMENT)
            X, Y, Ym = _band(row, np.arange(a, b))
            w = th[Y, X]
            scores = []
            for k in SHEAR_GRID:
                idx = np.round(X + k * (Y - Ym)).astype(int) - a + 200
                scores.append(np.var(np.bincount(idx, weights=w, minlength=b - a + 400)))
            xc = (a + b) / 2
            out.append((xc, float(_ymid(row, xc)), float(SHEAR_GRID[int(np.argmax(scores))])))
    return out


def vanishing_point(shears) -> tuple[float, float, float]:
    """Moindres carrés : chaque ligne passe par V, soit x_c + k y_c = x_v + k y_v. Retourne (x_v, y_v, résidu médian)."""
    A = np.array([[1.0, k] for _, _, k in shears])
    B = np.array([x + k * y for x, y, k in shears])
    (xv, yv), *_ = np.linalg.lstsq(A, B, rcond=None)
    return float(xv), float(yv), float(np.median(np.abs(B - A @ np.array([xv, yv]))))


def detect_lines(th: np.ndarray, row, xv: float, yv: float) -> tuple[np.ndarray, float]:
    """Positions des lignes de peinture, à la hauteur de référence y_c de la rangée (le long des droites vers V)."""
    from scipy.signal import find_peaks

    yc = float(_ymid(row, (row["x0"] + row["x1"]) / 2))
    X, Y, _ = _band(row, np.arange(max(0, row["x0"] - 20), min(th.shape[1], row["x1"] + 20)))
    xm = np.round(xv + (X - xv) * (yc - yv) / (Y - yv)).astype(int) + 200
    prof = np.bincount(xm, weights=th[Y, X], minlength=th.shape[1] + 400)
    prof = np.convolve(prof, [0.25, 0.5, 0.25], "same")
    peaks, _ = find_peaks(prof, distance=max(5, int(0.6 * row["w"])), prominence=np.percentile(prof, 90) * 0.25)
    lines = np.array([p - 200 for p in peaks if row["x0"] - 25 <= p - 200 <= row["x1"] + 25], dtype=float)
    return lines, yc


def _on_line(xm: float, yc: float, xv: float, yv: float, edge) -> tuple[float, float]:
    """Intersection de la droite (V, (xm, yc)) avec le bord de rangée y = edge(x)."""
    y = float(np.polyval(edge, xm))
    for _ in range(5):
        x = xv + (xm - xv) * (y - yv) / (yc - yv)
        y = float(np.polyval(edge, x))
    return xv + (xm - xv) * (y - yv) / (yc - yv), y


def build_adjusted_config(reference_bgr: np.ndarray, v1_config) -> tuple[dict[str, Any], dict[str, Any]]:
    """(JSON de configuration v2, rapport de construction)."""
    th = white_tophat(reference_bgr)
    rows = group_rows(v1_config.regions)
    xv, yv, resid = vanishing_point(local_shears(th, rows))
    W, H = v1_config.width, v1_config.height
    regions, report_rows = {}, []
    for i, row in enumerate(rows):
        lines, yc = detect_lines(th, row, xv, yv)
        if len(lines) < 2:
            raise ValueError(f"Rangée {i} : lignes de peinture introuvables")
        used = set()
        for r in row["regions"]:
            cx, cy = (r.bbox[0] + r.bbox[2]) / 2, (r.bbox[1] + r.bbox[3]) / 2
            xm = xv + (cx - xv) * (yc - yv) / (cy - yv)
            j = int(np.searchsorted(lines, xm)) - 1
            if not 0 <= j < len(lines) - 1:
                raise ValueError(f"{r.id} : centre hors des lignes détectées")
            if j in used:
                raise ValueError(f"{r.id} : deux places v1 dans le même emplacement")
            used.add(j)
            tl = _on_line(lines[j], yc, xv, yv, row["top"])
            tr = _on_line(lines[j + 1], yc, xv, yv, row["top"])
            br = _on_line(lines[j + 1], yc, xv, yv, row["bottom"])
            bl = _on_line(lines[j], yc, xv, yv, row["bottom"])
            pts = [[int(min(W - 1, max(0, round(x)))), int(min(H - 1, max(0, round(y))))] for x, y in (tl, tr, br, bl)]
            regions[r.id] = dict(id=r.id, type="polygon", points=pts)
        report_rows.append(dict(rangee=i, places_v1=len(row["regions"]), lignes_detectees=int(len(lines)),
                                ecarts_px=[round(float(d), 1) for d in np.diff(lines)]))
    v1_ids = [r.id for r in v1_config.regions]
    config = dict(
        reference=dict(camera_id=v1_config.camera_id, image=v1_config.reference_image, width=W, height=H),
        description="Configuration v2 : les 100 places de parking_auto.json redessinees en polygones a 4 sommets "
                    "entre les lignes de peinture (estimation automatique sur l'image de reference, a valider).",
        regions=[regions[k] for k in v1_ids],
    )
    parse_config(config)  # mêmes contrôles que la v1 : entiers, dans l'image, surface non nulle, pas d'auto-intersection
    report = dict(point_de_fuite=[round(xv, 1), round(yv, 1)], residu_median_px=round(resid, 2), rangees=report_rows)
    return config, report


def polygon_iou_pairs(config, threshold: float = 0.15) -> list[tuple[str, str, float]]:
    """Paires de régions dont l'IoU (rasterisé) atteint ``threshold``."""
    masks = []
    for r in config.regions:
        m = np.zeros((config.height, config.width), np.uint8)
        cv2.fillPoly(m, [np.array(r.polygon, np.int32)], 1)
        masks.append((r.id, m.astype(bool), r.bbox))
    out = []
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            a, b = masks[i][2], masks[j][2]
            if a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]:
                continue
            inter = np.logical_and(masks[i][1], masks[j][1]).sum()
            iou = inter / np.logical_or(masks[i][1], masks[j][1]).sum()
            if iou >= threshold:
                out.append((masks[i][0], masks[j][0], float(iou)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--v1", type=Path, default=V1_CONFIG)
    ap.add_argument("--output", type=Path, default=V2_CONFIG)
    args = ap.parse_args(argv)
    if args.output.resolve() == args.v1.resolve():
        raise ValueError("La configuration v1 ne doit pas être écrasée.")
    v1 = load_config(args.v1)
    path = ROOT / "demo_images" / v1.reference_image
    reference = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    config, report = build_adjusted_config(reference, v1)
    args.output.write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    v2 = load_config(args.output)
    report["paires_iou_0_15_v1"] = len(polygon_iou_pairs(v1))
    report["paires_iou_0_15_v2"] = len(polygon_iou_pairs(v2))
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
