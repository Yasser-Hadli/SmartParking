"""Étude comparative des choix de prétraitement et de descripteurs.

Chaque variante modifie UN seul choix par rapport à la configuration retenue
(96 x 96, niveaux de gris, aucun filtre, boîte englobante, HOG 8x8 + LBP (8, 1)).
Protocole : caractéristiques extraites sur Train et Validation, normaliseur
ajusté sur Train uniquement, SVM linéaire de référence ; le split Test n'est
jamais lu. Le classifieur sert uniquement d'instrument de mesure commun : il ne
remplace pas le modèle final de l'équipe.

Exemple :
    python -m smartparking.etude_comparative --output docs/figures/etude_comparative
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import binomtest
from skimage.feature import hog, local_binary_pattern
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from smartparking.feature_dataset import DEFAULT_MANIFEST_PATH, decode_crop_bgr, load_manifest

SEED = 20261225
C_GRID = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
SHARPEN_KERNEL = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)


@dataclass(frozen=True)
class Variant:
    name: str
    groupe: str
    taille: int = 96
    filtre: str = "aucun"
    masque: str = "aucun"          # aucun | ellipse | losange (proxys de polygone)
    ratio: str = "etirement"       # etirement | padding
    couleur: bool = False
    hog_ppc: int = 8
    lbp_p: int = 8
    lbp_r: float = 1.0
    descripteur: str = "hog_lbp"   # hog | lbp | hog_lbp
    bruit_test: bool = False       # évaluer aussi sur Validation bruitée


BASE = Variant("reference (96, gris, sans filtre, bbox, HOG+LBP)", "reference", bruit_test=True)


def variants() -> list[Variant]:
    v = [BASE]
    for s in (32, 48, 64, 128):
        v.append(replace(BASE, name=f"taille {s}x{s}", groupe="taille", taille=s, bruit_test=False))
    for f in ("gaussien3", "gaussien5", "median3", "median5", "moyenneur3", "sharpening", "unsharp", "egalisation"):
        v.append(replace(BASE, name=f"filtre {f}", groupe="filtre", filtre=f))
    for m in ("ellipse", "losange"):
        v.append(replace(BASE, name=f"masque {m} (proxy polygone)", groupe="region", masque=m, bruit_test=False))
    v.append(replace(BASE, name="padding (ratio conserve)", groupe="region", ratio="padding", bruit_test=False))
    v.append(replace(BASE, name="HOG couleur + LBP", groupe="couleur", couleur=True, bruit_test=False))
    for d in ("hog", "lbp"):
        v.append(replace(BASE, name=f"descripteur {d} seul", groupe="descripteur", descripteur=d, bruit_test=False))
    for p in (12, 16):
        v.append(replace(BASE, name=f"HOG cellule {p}x{p}", groupe="parametres", hog_ppc=p, bruit_test=False))
    for p, r in ((16, 2.0), (24, 3.0)):
        v.append(replace(BASE, name=f"LBP P={p} R={r:g}", groupe="parametres", lbp_p=p, lbp_r=r, bruit_test=False))
    v.append(replace(BASE, name="combinaison 64 + padding", groupe="combinaison", taille=64, ratio="padding"))
    v.append(replace(BASE, name="combinaison 64 + padding + median5", groupe="combinaison", taille=64,
                     ratio="padding", filtre="median5"))
    return v


# ---------------------------------------------------------------- prétraitement
def resize_like_prepare(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Même règle que prepare.py : INTER_AREA si réduction, INTER_LINEAR sinon."""
    shrink = w < img.shape[1] or h < img.shape[0]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)


def letterbox(img: np.ndarray, bbox_w: float, bbox_h: float, size: int) -> np.ndarray:
    """Reconstitue le ratio d'origine de la boîte puis complète en carré (bord noir)."""
    scale = size / max(bbox_w, bbox_h)
    w, h = max(1, round(bbox_w * scale)), max(1, round(bbox_h * scale))
    inner = resize_like_prepare(img, w, h)
    out = np.zeros((size, size) + img.shape[2:], dtype=img.dtype)
    y0, x0 = (size - h) // 2, (size - w) // 2
    out[y0:y0 + h, x0:x0 + w] = inner
    return out


def region_mask(size: int, kind: str) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    c = size // 2
    if kind == "ellipse":
        cv2.ellipse(mask, (c, c), (c - 1, c - 1), 0, 0, 360, 255, -1)
    elif kind == "losange":
        pts = np.array([[c, 0], [size - 1, c], [c, size - 1], [0, c]], dtype=np.int32)
        cv2.fillConvexPoly(mask, pts, 255)
    else:
        raise ValueError(kind)
    return mask


def apply_filter(gray: np.ndarray, name: str) -> np.ndarray:
    if name == "aucun":
        return gray
    if name == "gaussien3":
        return cv2.GaussianBlur(gray, (3, 3), 0)
    if name == "gaussien5":
        return cv2.GaussianBlur(gray, (5, 5), 0)
    if name == "median3":
        return cv2.medianBlur(gray, 3)
    if name == "median5":
        return cv2.medianBlur(gray, 5)
    if name == "moyenneur3":
        return cv2.blur(gray, (3, 3))
    if name == "sharpening":
        return cv2.filter2D(gray, -1, SHARPEN_KERNEL)
    if name == "unsharp":
        return cv2.addWeighted(gray, 1.5, cv2.GaussianBlur(gray, (5, 5), 1.0), -0.5, 0)
    if name == "egalisation":
        return cv2.equalizeHist(gray)
    raise ValueError(f"Filtre inconnu : {name}")


def preprocess(img_bgr: np.ndarray, v: Variant, bbox_w: float, bbox_h: float) -> np.ndarray:
    """Retourne l'image (gris uint8, ou BGR si v.couleur) prête pour les descripteurs."""
    if v.ratio == "padding":
        img = letterbox(img_bgr, bbox_w, bbox_h, v.taille)
    elif v.taille != img_bgr.shape[0]:
        img = resize_like_prepare(img_bgr, v.taille, v.taille)
    else:
        img = img_bgr
    out = img if v.couleur else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if not v.couleur:
        out = apply_filter(out, v.filtre)
    if v.masque != "aucun":
        mask = region_mask(v.taille, v.masque)
        out = cv2.bitwise_and(out, out, mask=mask)
    return out


def describe(img: np.ndarray, v: Variant) -> np.ndarray:
    """HOG et/ou LBP ; avec un masque, l'histogramme LBP ne compte que l'intérieur."""
    parts = []
    if v.descripteur in ("hog", "hog_lbp"):
        kw = dict(orientations=9, pixels_per_cell=(v.hog_ppc, v.hog_ppc), cells_per_block=(2, 2),
                  block_norm="L2-Hys", transform_sqrt=True, feature_vector=True)
        if v.couleur:
            parts.append(hog(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), channel_axis=-1, **kw))
        else:
            parts.append(hog(img, **kw))
    if v.descripteur in ("lbp", "hog_lbp"):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        codes = local_binary_pattern(gray, P=v.lbp_p, R=v.lbp_r, method="uniform")
        if v.masque != "aucun":
            codes = codes[region_mask(gray.shape[0], v.masque) > 0]
        bins = v.lbp_p + 2
        hist, _ = np.histogram(codes.ravel(), bins=bins, range=(0, bins))
        parts.append(hist / max(hist.sum(), 1))
    return np.concatenate(parts).astype(np.float32)


# ---------------------------------------------------------------- perturbations
def add_noise(images: np.ndarray, kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "gaussien_sigma15":
        noisy = images.astype(np.float32) + rng.normal(0, 15, images.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    if kind == "poivre_sel_5pc":
        out = images.copy()
        u = rng.random(images.shape[:3])
        out[u < 0.025] = 0
        out[u > 0.975] = 255
        return out
    raise ValueError(kind)


# ---------------------------------------------------------------- mesure
def _extract_chunk(images, bboxes, v):
    return np.vstack([describe(preprocess(im, v, w, h), v) for im, (w, h) in zip(images, bboxes)])


def extract(images: np.ndarray, bboxes: np.ndarray, v: Variant, n_jobs: int) -> np.ndarray:
    chunks = np.array_split(np.arange(len(images)), max(1, n_jobs * 4))
    parts = Parallel(n_jobs=n_jobs)(delayed(_extract_chunk)(images[c], bboxes[c], v) for c in chunks if len(c))
    return np.vstack(parts)


def time_per_image(images: np.ndarray, bboxes: np.ndarray, v: Variant, n: int = 300) -> float:
    t0 = time.perf_counter()
    for im, (w, h) in zip(images[:n], bboxes[:n]):
        describe(preprocess(im, v, w, h), v)
    return (time.perf_counter() - t0) / min(n, len(images)) * 1000


def mcnemar_p(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    """Test exact de McNemar entre deux classifieurs sur les mêmes exemples."""
    a_ok, b_ok = pred_a == y, pred_b == y
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    if b + c == 0:
        return 1.0
    return float(binomtest(min(b, c), b + c, 0.5).pvalue)


def fit_eval(x_tr, y_tr, x_va, y_va):
    scaler = StandardScaler().fit(x_tr)
    xs_tr, xs_va = scaler.transform(x_tr), scaler.transform(x_va)
    best = None
    for c in C_GRID:
        clf = LinearSVC(C=c, dual="auto", max_iter=20000, random_state=SEED)
        t0 = time.perf_counter()
        clf.fit(xs_tr, y_tr)
        fit_s = time.perf_counter() - t0
        pred = clf.predict(xs_va)
        acc = accuracy_score(y_va, pred)
        if best is None or acc > best["acc"]:
            best = dict(acc=acc, f1=f1_score(y_va, pred), C=c, fit_s=fit_s, pred=pred, clf=clf, scaler=scaler)
    return best


def load_split(manifest: Path, split: str, limit: int | None):
    rows = load_manifest(manifest, split=split)
    if limit:
        rng = np.random.default_rng(SEED)
        rows = [rows[i] for i in sorted(rng.choice(len(rows), size=min(limit, len(rows)), replace=False))]
    images = np.stack([decode_crop_bgr(r.filepath) for r in rows])
    y = np.array([r.label for r in rows], dtype=np.int64)
    return images, y


def load_bboxes(manifest: Path, split: str, limit: int | None) -> np.ndarray:
    with manifest.open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == split]
    if limit:
        rng = np.random.default_rng(SEED)
        rows = [rows[i] for i in sorted(rng.choice(len(rows), size=min(limit, len(rows)), replace=False))]
    return np.array([[float(r["bbox_w"]), float(r["bbox_h"])] for r in rows], dtype=np.float32)


def save_montages(images: np.ndarray, y: np.ndarray, out: Path) -> None:
    """Planches visuelles : filtres et tailles sur une vignette libre et une occupée."""
    picks = [int(np.flatnonzero(y == 0)[3]), int(np.flatnonzero(y == 1)[3])]
    filtres = ["aucun", "gaussien5", "median5", "sharpening", "egalisation"]
    rows = []
    for i in picks:
        gray = cv2.cvtColor(images[i], cv2.COLOR_BGR2GRAY)
        tiles = [cv2.resize(apply_filter(gray, f), (192, 192), interpolation=cv2.INTER_NEAREST) for f in filtres]
        rows.append(np.hstack(tiles))
    planche = np.vstack(rows)
    head = np.full((28, planche.shape[1]), 255, np.uint8)
    for k, f in enumerate(filtres):
        cv2.putText(head, f, (k * 192 + 6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "planche_filtres.png"), np.vstack([head, planche]))

    tiles = []
    for s in (32, 48, 64, 96, 128):
        small = resize_like_prepare(images[picks[1]], s, s)
        tile = cv2.resize(small, (192, 192), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, f"{s}x{s}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    cv2.imwrite(str(out / "planche_tailles.png"), np.hstack(tiles))

    gray = cv2.cvtColor(images[picks[1]], cv2.COLOR_BGR2GRAY)
    masks = [gray] + [cv2.bitwise_and(gray, gray, mask=region_mask(96, m)) for m in ("ellipse", "losange")]
    cv2.imwrite(str(out / "planche_masques.png"),
                np.hstack([cv2.resize(m, (192, 192), interpolation=cv2.INTER_NEAREST) for m in masks]))


def remeasure_times(manifest: Path, output: Path, n: int = 300, repeats: int = 5) -> None:
    """Re-mesure les temps d'extraction sur un seul processus et met à jour resultats.csv / .json."""
    images, _ = load_split(manifest, "valid", None)
    bboxes = load_bboxes(manifest, "valid", None)
    data = json.loads((output / "resultats.json").read_text(encoding="utf-8"))
    by_name = {v.name: v for v in variants()}
    for row in data["resultats"]:
        v = by_name[row["name"]]
        time_per_image(images, bboxes, v, n=50)  # chauffe
        row["ms_par_image"] = round(min(time_per_image(images, bboxes, v, n=n) for _ in range(repeats)), 3)
        print(f"temps {v.name:<55} {row['ms_par_image']:.2f} ms/img", flush=True)
    data["protocole"]["temps"] = (f"mesures separees, machine au repos : un processus, chauffe 50 images, "
                                  f"minimum de {repeats} passes sur {n} vignettes Validation")
    (output / "resultats.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "resultats.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    times = {r["name"]: r["ms_par_image"] for r in data["resultats"]}
    for r in rows:
        r["ms_par_image"] = times[r["name"]]
    with (output / "resultats.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit-train", type=int, default=None, help="sous-échantillon Train (essai rapide)")
    ap.add_argument("--limit-valid", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--temps-seulement", action="store_true",
                    help="re-mesurer seulement ms_par_image (machine au repos) dans des résultats existants")
    args = ap.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.temps_seulement:
        remeasure_times(args.manifest, args.output)
        return

    x_tr_img, y_tr = load_split(args.manifest, "train", args.limit_train)
    x_va_img, y_va = load_split(args.manifest, "valid", args.limit_valid)
    bb_tr = load_bboxes(args.manifest, "train", args.limit_train)
    bb_va = load_bboxes(args.manifest, "valid", args.limit_valid)
    print(f"Train {len(y_tr)}  Validation {len(y_va)}  (Test non lu)", flush=True)
    save_montages(x_va_img, y_va, args.output)

    noisy = {k: add_noise(x_va_img, k, SEED) for k in ("gaussien_sigma15", "poivre_sel_5pc")}
    results, base_pred, base_noisy = [], None, {}
    for v in variants():
        t0 = time.perf_counter()
        f_tr = extract(x_tr_img, bb_tr, v, args.jobs)
        f_va = extract(x_va_img, bb_va, v, args.jobs)
        best = fit_eval(f_tr, y_tr, f_va, y_va)
        row = dict(asdict(v), dimension=int(f_tr.shape[1]), accuracy=round(best["acc"] * 100, 2),
                   f1=round(best["f1"] * 100, 2), C=best["C"],
                   C_en_borne=best["C"] in (C_GRID[0], C_GRID[-1]),
                   entrainement_s=round(best["fit_s"], 2), erreurs=int(np.sum(best["pred"] != y_va)))
        if v is BASE:
            base_pred = best["pred"]
        row["p_mcnemar_vs_ref"] = None if v is BASE else round(mcnemar_p(y_va, base_pred, best["pred"]), 4)
        if v.bruit_test:
            for k, imgs in noisy.items():
                fx = best["scaler"].transform(extract(imgs, bb_va, v, args.jobs))
                pred = best["clf"].predict(fx)
                row[f"acc_{k}"] = round(accuracy_score(y_va, pred) * 100, 2)
                if v is BASE:
                    base_noisy[k] = pred
                else:
                    row[f"p_{k}_vs_ref"] = round(mcnemar_p(y_va, base_noisy[k], pred), 4)
        results.append(row)
        print(f"{v.name:<55} acc={row['accuracy']:6.2f}  dim={row['dimension']:5d}  C={row['C']:g}  "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)

    # Temps mesurés à la fin, sur un seul processus, une fois les calculs parallèles terminés.
    for v, row in zip(variants(), results):
        time_per_image(x_va_img, bb_va, v, n=50)  # chauffe
        row["ms_par_image"] = round(min(time_per_image(x_va_img, bb_va, v) for _ in range(3)), 3)
        print(f"temps {v.name:<55} {row['ms_par_image']:.2f} ms/img", flush=True)

    keys = list(dict.fromkeys(k for r in results for k in r))
    with (args.output / "resultats.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(results)
    meta = dict(seed=SEED, C_grid=C_GRID, n_train=len(y_tr), n_valid=len(y_va), test_lu=False,
                classifieur="StandardScaler (Train) + LinearSVC, C choisi sur Validation parmi C_grid")
    (args.output / "resultats.json").write_text(json.dumps(dict(protocole=meta, resultats=results),
                                                           ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
