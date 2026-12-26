"""Géométrie V3 des 256 places : P001–P100 vérifiées (XML), P101–P256 contrôlées et corrigées automatiquement.

Aucune décision humaine n'est simulée. Chaque critère est CALIBRÉ sur les 100 places dont la géométrie
officielle (XML PKLot) est connue, puis appliqué aux 156 candidates.

1. Fond vide : médiane pixel à pixel des images d'aube (<= 6 h) des dates TRAIN uniquement dont
   l'occupation XML P001–P100 est <= 2 % (au plus 3 images par date). Aucune image Test.
2. Signal de présence (sans étiquette) : |r(image) - r(fond)|, avec r = gris / flou gaussien(σ=12)
   (normalisation locale de l'éclairage). Moyenne dans un polygone = indice d'occupation.
3. Cohérence temporelle : dans une place bien placée, la moitié gauche et la moitié droite (resp.
   haut et bas) sont couvertes par la même voiture aux mêmes instants : leurs séries temporelles sont
   très corrélées. Un polygone à cheval sur deux places ou sur l'allée perd cette corrélation.
   Seuil = 5e centile des places XML exactes, mesuré sur des images Validation (hors recherche).
4. Correction : translation seule (forme conservée), cherchée sur les images Train dans ±1/2 largeur
   et ±0,4 hauteur. Acceptée SEULEMENT si l'original échoue au contrôle, si la position corrigée le
   réussit sur les images Validation (jamais utilisées pour la recherche) et si elle ne chevauche ni une
   place vérifiée ni une autre candidate. La même procédure est mesurée sur des polygones XML décalés
   volontairement (taux de récupération publié).
5. Niveaux de fiabilité : « verifiee » (P001–P100, XML), « estimee » (candidate qui passe tous les
   contrôles, telle quelle ou corrigée), « non_fiable » (échec : motif enregistré, place affichée en gris,
   jamais supprimée).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from smartparking import dataset_v3 as D
from smartparking.pipeline_v2 import order_corners
from smartparking.pklot_raw import load_allowed_dates

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "annotations" / "v3" / "pilote" / "geometrie_candidates_1280.json"
IMAGE_TABLE = ROOT / "annotations" / "v3" / "images_train_valid.csv"
MODELS_V3 = ROOT / "models" / "v3"
OUT_DIR = ROOT / "annotations" / "v3" / "geometrie_auto"
CONFIG_256 = ROOT / "configs" / "parking_v3_256.json"
REFERENCE_IMAGE = "2012-10-12_06_57_32"   # même scène que la référence V1/V2 (date Train), en 1280×720

SEED = 20261225
SIGMA = 12.0
EVIDENCE_SCALE = 200.0          # stockage uint8 : valeur = 200 × signal (saturé à 255)
DAWN_MAX_HOUR = 6
DAWN_MAX_OCC = 2.0
DAWN_PER_DATE = 3
DAY_HOURS = (8, 17)
N_FRAMES = {"train": 800, "valid": 400}
SEARCH_DX, SEARCH_DY = 0.5, 0.4          # fractions de la largeur / hauteur du rectangle englobant
COHERENCE_QUANTILE = 0.05
MIN_OCCUPANCY = 0.02                     # une « place » jamais occupée n'est pas vérifiable
MIN_INSIDE = 0.95
MAX_IOU = 0.10
MIN_GAIN = 0.02


# ============================================================== fond vide et signal de présence
def local_ratio(image_bgr: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return g / (cv2.GaussianBlur(g, (0, 0), SIGMA) + 1.0)


def gradient(image_bgr: np.ndarray) -> np.ndarray:
    """Norme du gradient (Sobel) du gris, normalisée par la luminosité médiane de l'image."""
    g = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return np.sqrt(gx * gx + gy * gy) / (float(np.median(g)) + 1.0)


def evidence(image_bgr: np.ndarray, background_ratio: np.ndarray) -> np.ndarray:
    """Carte (H, W) float32 : écart local à l'image du parking vide (0 = identique)."""
    return np.abs(local_ratio(image_bgr) - background_ratio)


def _table(split: str | None = None) -> list[dict]:
    allowed, _ = load_allowed_dates()
    with open(IMAGE_TABLE, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f)]
    for r in rows:
        if allowed.get(r["date"]) != r["split"]:
            raise ValueError(f"{r['image']} : date hors Train/Validation")
    return [r for r in rows if split is None or r["split"] == split]


def dawn_images() -> list[str]:
    by_date: dict[str, list[dict]] = {}
    for r in _table("train"):      # Train seulement : la Validation reste indépendante du modèle
        if int(r["heure"]) <= DAWN_MAX_HOUR and r["taux_occupation"] != "" and float(r["taux_occupation"]) <= DAWN_MAX_OCC:
            by_date.setdefault(r["date"], []).append(r)
    out = []
    for d in sorted(by_date):
        rows = sorted(by_date[d], key=lambda r: (int(r["heure"]), int(r["minute"])))
        out.extend(r["image"] for r in rows[-DAWN_PER_DATE:])
    return out


def build_background(images_root: Path) -> tuple[np.ndarray, list[str]]:
    allowed, _ = load_allowed_dates()
    files = D.index_files(images_root, ".jpg", allowed)
    names = dawn_images()
    stack = np.stack([D.read_bgr(files[n]) for n in names])
    return np.median(stack, axis=0).astype(np.uint8), names


def day_frames(split: str) -> list[str]:
    rows = [r for r in _table(split) if DAY_HOURS[0] <= int(r["heure"]) <= DAY_HOURS[1]]
    rng = np.random.default_rng(SEED + (0 if split == "train" else 1))
    pick = rng.choice(len(rows), size=min(N_FRAMES[split], len(rows)), replace=False)
    return sorted(rows[i]["image"] for i in pick)


def evidence_stack(names: Sequence[str], images_root: Path, background: np.ndarray) -> np.ndarray:
    allowed, _ = load_allowed_dates()
    files = D.index_files(images_root, ".jpg", allowed)
    rb = local_ratio(background)
    out = np.empty((len(names), *background.shape[:2]), np.uint8)
    for i, n in enumerate(names):
        out[i] = np.clip(evidence(D.read_bgr(files[n]), rb) * EVIDENCE_SCALE, 0, 255).astype(np.uint8)
    return out


# ============================================================== séries temporelles par polygone
def _window(polys: Sequence[np.ndarray], shape) -> tuple[int, int, int, int]:
    a = np.vstack(polys)
    x0, y0 = np.floor(a.min(0)).astype(int)
    x1, y1 = np.ceil(a.max(0)).astype(int) + 1
    return max(x0, 0), max(y0, 0), min(x1, shape[1]), min(y1, shape[0])


def _mask(poly: np.ndarray, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    m = np.zeros((h, w), np.float32)
    cv2.fillPoly(m, [np.int32(np.rint(np.asarray(poly, float) - [x0, y0]))], 1.0)
    return m.ravel()


def halves(quad) -> list[np.ndarray]:
    """Moitiés gauche, droite, haute, basse d'un quadrilatère."""
    tl, tr, br, bl = order_corners(quad).astype(float)
    mt, mb, ml, mr = (tl + tr) / 2, (bl + br) / 2, (tl + bl) / 2, (tr + br) / 2
    return [np.array(p) for p in ([tl, mt, mb, bl], [mt, tr, br, mb], [tl, tr, mr, ml], [ml, mr, br, bl])]


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-6 or b.std() < 1e-6:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _series(stack: np.ndarray, masks: np.ndarray, x0: int, y0: int, x1: int, y1: int, chunk: int = 200) -> np.ndarray:
    """Moyenne du signal dans chaque masque, image par image : (n_images, n_masques), par paquets (mémoire bornée)."""
    out = []
    for i in range(0, len(stack), chunk):
        W = stack[i:i + chunk, y0:y1, x0:x1].reshape(-1, (y1 - y0) * (x1 - x0)).astype(np.float32)
        out.append(W @ masks.T)
    return np.vstack(out) / EVIDENCE_SCALE / masks.sum(1)


def inside_fraction(q, shape=(720, 1280)) -> float:
    q = np.asarray(q, float)
    clipped = np.clip(q, [0, 0], [shape[1] - 1, shape[0] - 1])
    tot = abs(cv2.contourArea(np.float32(q)))
    return float(min(1.0, abs(cv2.contourArea(np.float32(clipped))) / tot)) if tot > 0 else 0.0


def scores_for(stack: np.ndarray, polys: Sequence[np.ndarray], threshold: float) -> list[dict]:
    """Pour des polygones VOISINS (même fenêtre) : corrélation gauche/droite, haut/bas, fréquence
    d'occupation et part de la surface dans l'image."""
    x0, y0, x1, y1 = _window(polys, stack.shape[1:])
    w, h = x1 - x0, y1 - y0
    out = []
    masks, valid_idx = [], []
    for k, q in enumerate(polys):
        m = np.stack([_mask(p, x0, y0, w, h) for p in [np.asarray(q, float), *halves(q)]])
        if (m.sum(1) >= 4).all():
            masks.append(m)
            valid_idx.append(k)
    S = _series(stack, np.vstack(masks), x0, y0, x1, y1) if masks else None
    pos = {k: j for j, k in enumerate(valid_idx)}
    for k, q in enumerate(polys):
        if k not in pos:
            out.append(dict(corr_gd=float("nan"), corr_hb=float("nan"), occupation=0.0, inside=inside_fraction(q)))
            continue
        s = S[:, 5 * pos[k]:5 * pos[k] + 5]
        out.append(dict(corr_gd=_corr(s[:, 1], s[:, 2]), corr_hb=_corr(s[:, 3], s[:, 4]),
                        occupation=float((s[:, 0] > threshold).mean()), inside=inside_fraction(q)))
    return out


def score_one(stack: np.ndarray, poly, threshold: float) -> dict:
    return scores_for(stack, [np.asarray(poly, float)], threshold)[0]


def coherence(s: dict) -> float:
    v = min(s["corr_gd"], s["corr_hb"])
    return float("nan") if np.isnan(v) else v


def search_shift(stack: np.ndarray, poly, threshold: float) -> tuple[np.ndarray, float]:
    """Translation (dx, dy) qui maximise la cohérence sur ``stack`` ; retourne (polygone, cohérence)."""
    q = np.asarray(poly, float)
    bw, bh = np.ptp(q[:, 0]), np.ptp(q[:, 1])
    sx, sy = max(1, int(round(bw / 16))), max(1, int(round(bh / 12)))
    dxs = np.arange(-int(SEARCH_DX * bw), int(SEARCH_DX * bw) + 1, sx)
    dys = np.arange(-int(SEARCH_DY * bh), int(SEARCH_DY * bh) + 1, sy)
    cands = [q + [dx, dy] for dy in dys for dx in dxs]
    cands = [c for c in cands if c[:, 0].min() >= 0 and c[:, 1].min() >= 0
             and c[:, 0].max() <= stack.shape[2] - 1 and c[:, 1].max() <= stack.shape[1] - 1]
    if not cands:
        return q, float("nan")
    sc = [coherence(s) if s["occupation"] >= MIN_OCCUPANCY else float("nan")
          for s in scores_for(stack, cands, threshold)]
    if np.all(np.isnan(sc)):
        return q, float("nan")
    i = int(np.nanargmax(sc))
    return cands[i], float(sc[i])


# ============================================================== chevauchements
def iou(a, b, shape=(720, 1280)) -> float:
    x0, y0, x1, y1 = _window([np.asarray(a, float), np.asarray(b, float)], shape)
    w, h = x1 - x0, y1 - y0
    ma, mb = _mask(a, x0, y0, w, h) > 0, _mask(b, x0, y0, w, h) > 0
    u = (ma | mb).sum()
    return float((ma & mb).sum() / u) if u else 0.0


# ============================================================== calibration sur les places XML
@dataclass
class Calibration:
    occupation_threshold: float
    coherence_threshold: float
    evidence_auc_valid: float
    xml_coherence_valid: list[float]
    recovery: dict


def calibrate(train: np.ndarray, valid: np.ndarray, train_names, valid_names, xml_root: Path) -> Calibration:
    from sklearn.metrics import roc_auc_score
    allowed, _ = load_allowed_dates()
    xmls = D.index_files(xml_root, ".xml", allowed)
    places = D.load_places()
    polys = [np.asarray(p.polygon_1280, float) for p in places]

    def series(stack):
        cols = []
        for q in polys:
            x0, y0, x1, y1 = _window([q], stack.shape[1:])
            cols.append(_series(stack, _mask(q, x0, y0, x1 - x0, y1 - y0)[None], x0, y0, x1, y1)[:, 0])
        return np.stack(cols, axis=1)

    def labels(names):
        return np.array([[np.nan if v is None else v for v in D.xml_labels(xmls[n], places)] for n in names])

    st, lt = series(train).ravel(), labels(train_names).ravel()
    ok = ~np.isnan(lt)
    # seuil du signal : meilleure exactitude équilibrée sur Train
    grid = np.quantile(st[ok], np.linspace(0.01, 0.99, 197))
    bal = [0.5 * ((st[ok][lt[ok] == 0] <= t).mean() + (st[ok][lt[ok] == 1] > t).mean()) for t in grid]
    thr = float(grid[int(np.argmax(bal))])
    sv, lv = series(valid).ravel(), labels(valid_names).ravel()
    okv = ~np.isnan(lv)
    auc = float(roc_auc_score(lv[okv], sv[okv]))
    xml_coh = [coherence(score_one(valid, q, thr)) for q in polys]
    cthr = float(np.nanquantile(xml_coh, COHERENCE_QUANTILE))
    # récupération de décalages volontaires : recherche sur Train, contrôle sur Validation
    rng = np.random.default_rng(SEED)
    rec = {}
    for name, fx, fy in (("exact", 0.0, 0.0), ("0.25L", 0.25, 0.0), ("0.5L", 0.5, 0.0),
                         ("0.25H", 0.0, 0.25), ("0.4H", 0.0, 0.4)):
        errs, ok_rule, moved_rule = [], 0, 0
        for q in polys:
            bw, bh = np.ptp(q[:, 0]), np.ptp(q[:, 1])
            sign = rng.choice([-1, 1])
            start = q + [sign * fx * bw, sign * fy * bh]
            decision = decide(train, valid, start, thr, cthr, [], [])
            final = decision["points"]
            c_err = np.linalg.norm(final.mean(0) - q.mean(0)) / max(bw, 1.0)
            errs.append(c_err)
            ok_rule += decision["statut"] == "estimee"
            moved_rule += decision["correction"]
        errs = np.array(errs)
        rec[name] = dict(erreur_centre_mediane_en_largeurs=round(float(np.median(errs)), 3),
                         part_erreur_inf_0_15_largeur=round(float((errs < 0.15).mean()), 3),
                         part_acceptee_estimee=round(ok_rule / len(polys), 3),
                         part_corrigee=round(moved_rule / len(polys), 3))
    return Calibration(thr, cthr, auc, [round(v, 4) for v in xml_coh], rec)


# ============================================================== décision par candidate
def decide(train: np.ndarray, valid: np.ndarray, poly, thr: float, cthr: float,
           fixed: Sequence[np.ndarray], others: Sequence[np.ndarray]) -> dict:
    q = np.asarray(poly, float)
    orig = score_one(valid, q, thr)
    c0 = coherence(orig)
    reasons = []
    if orig["inside"] < MIN_INSIDE:
        reasons.append(f"hors image ({100 * (1 - orig['inside']):.0f} % de la surface)")
    if orig["occupation"] < MIN_OCCUPANCY:
        reasons.append(f"jamais occupée ({100 * orig['occupation']:.1f} % des images) : pas une place vérifiable")
    passes = not reasons and not np.isnan(c0) and c0 >= cthr
    result = dict(points=q, statut="estimee" if passes else "non_fiable", correction=False,
                  coherence_origine=c0, coherence_finale=c0, occupation=orig["occupation"], motifs=reasons)
    if passes:
        return _overlaps(result, fixed, others)
    if reasons:                       # échec rédhibitoire : aucune correction tentée
        return result
    best, _ = search_shift(train, q, thr)
    new = score_one(valid, best, thr)
    c1 = coherence(new)
    if (not np.isnan(c1) and c1 >= cthr and (np.isnan(c0) or c1 >= c0 + MIN_GAIN)
            and new["inside"] >= MIN_INSIDE and new["occupation"] >= MIN_OCCUPANCY):
        result.update(points=best, statut="estimee", correction=True, coherence_finale=c1,
                      occupation=new["occupation"])
        return _overlaps(result, fixed, others)
    result["motifs"] = [f"cohérence temporelle insuffisante ({c0:.3f} < {cthr:.3f}), aucune correction justifiée"]
    return result


def _overlaps(result: dict, fixed: Sequence[np.ndarray], others: Sequence[np.ndarray]) -> dict:
    for label, group in (("place vérifiée", fixed), ("autre candidate", others)):
        worst = max((iou(result["points"], g) for g in group), default=0.0)
        if worst > MAX_IOU:
            result.update(statut="non_fiable", motifs=result["motifs"] + [f"chevauche une {label} (IoU {worst:.2f})"])
    return result


# ============================================================== audit complet
def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(images_root: Path, xml_root: Path, cache_dir: Path) -> dict:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    MODELS_V3.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bg_path = MODELS_V3 / "fond_vide_1280.png"
    background, dawn = build_background(images_root)
    if bg_path.exists():
        if not np.array_equal(cv2.imread(str(bg_path)), background):
            raise FileExistsError(f"{bg_path} existe avec un autre contenu : jamais écrasé.")
    else:
        cv2.imwrite(str(bg_path), background)
    ref_path = MODELS_V3 / "reference_1280.jpg"
    if not ref_path.exists():   # image de référence du cadrage : copie octet pour octet d'une image Train
        allowed, _ = load_allowed_dates()
        src = D.index_files(images_root, ".jpg", allowed)[REFERENCE_IMAGE]
        ref_path.write_bytes(Path(src).read_bytes())
    names = {s: day_frames(s) for s in ("train", "valid")}
    stacks = {}
    for s in ("train", "valid"):
        p = cache_dir / f"evidence_{s}_{len(names[s])}.npy"
        if p.exists():
            stacks[s] = np.load(p)
        else:
            stacks[s] = evidence_stack(names[s], images_root, background)
            np.save(p, stacks[s])
    cal = calibrate(stacks["train"], stacks["valid"], names["train"], names["valid"], xml_root)
    verified = [np.asarray(p.polygon_1280, float) for p in D.load_places()]
    cand = json.loads(CANDIDATES.read_text(encoding="utf-8"))["regions"]
    decisions = {}
    for r in cand:                                   # 1er passage : décisions individuelles
        decisions[r["id"]] = decide(stacks["train"], stacks["valid"], r["points"], cal.occupation_threshold,
                                    cal.coherence_threshold, verified, [])
    kept = [d["points"] for d in decisions.values() if d["statut"] == "estimee"]
    for pid, d in decisions.items():                # 2e passage : chevauchements entre candidates retenues
        if d["statut"] == "estimee":
            others = [k for k in kept if k is not d["points"]]
            _overlaps(d, [], others)
    rows, regions = [], []
    for p, q in zip(D.load_places(), verified):
        regions.append(dict(id=p.place_id, type="polygon", points=np.rint(q).astype(int).tolist(),
                            fiabilite="verifiee", source="XML PKLot officiel"))
    for r in cand:
        d = decisions[r["id"]]
        pts = np.clip(np.rint(d["points"]), 0, [1279, 719]).astype(int)
        regions.append(dict(id=r["id"], type="polygon", points=pts.tolist(), fiabilite=d["statut"],
                            source=("candidate corrigée automatiquement" if d["correction"] else "candidate d'origine"),
                            motif="; ".join(d["motifs"])))
        rows.append(dict(place_id=r["id"], fiabilite=d["statut"], correction=int(d["correction"]),
                         coherence_origine=_fmt(d["coherence_origine"]), coherence_finale=_fmt(d["coherence_finale"]),
                         occupation=_fmt(d["occupation"]), points_origine=_pts(r["points"]),
                         points_finaux=_pts(pts), motif="; ".join(d["motifs"])))
    report = dict(
        methode=__doc__.strip().splitlines()[0],
        images_aube=dawn, images_train=names["train"], images_valid=names["valid"],
        fond_vide_sha256=sha256(bg_path), candidates_sha256=sha256(CANDIDATES),
        seuil_occupation_signal=round(cal.occupation_threshold, 5),
        seuil_coherence=round(cal.coherence_threshold, 4),
        auc_signal_validation=round(cal.evidence_auc_valid, 5),
        coherence_xml_validation=cal.xml_coherence_valid,
        recuperation_decalages_xml=cal.recovery,
        effectifs={k: sum(1 for x in regions if x["fiabilite"] == k) for k in ("verifiee", "estimee", "non_fiable")},
        corrigees=sum(1 for d in decisions.values() if d["correction"] and d["statut"] == "estimee"),
    )
    _write_csv(OUT_DIR / "audit_p101_p256.csv", rows)
    (OUT_DIR / "audit_rapport.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    config = dict(reference=dict(camera_id="pklot_pucpr", image="models/v3/reference_1280.jpg", width=1280, height=720),
                  description=("Configuration V3 : 256 places. P001–P100 vérifiées (XML PKLot). P101–P256 : "
                               "candidates contrôlées automatiquement (cohérence temporelle calibrée sur les XML) ; "
                               "'estimee' = contrôle réussi, 'non_fiable' = échec, jamais analysée comme fiable."),
                  audit=dict(rapport="annotations/v3/geometrie_auto/audit_rapport.json",
                             seuil_coherence=report["seuil_coherence"]),
                  regions=regions)
    text = json.dumps(config, ensure_ascii=False, indent=1) + "\n"
    if CONFIG_256.exists() and CONFIG_256.read_text(encoding="utf-8") != text:
        raise FileExistsError(f"{CONFIG_256} existe avec un autre contenu : jamais écrasé.")
    CONFIG_256.write_text(text, encoding="utf-8")
    return report


def _fmt(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}"


def _pts(p) -> str:
    return ";".join(f"{int(round(x))} {int(round(y))}" for x, y in np.asarray(p, float))


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images-root", type=Path, required=True)
    ap.add_argument("--xml-root", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True, help="dossier HORS dépôt pour les cartes de présence")
    a = ap.parse_args(argv)
    rep = run(a.images_root, a.xml_root, a.cache)
    print(json.dumps({k: rep[k] for k in ("seuil_occupation_signal", "seuil_coherence", "auc_signal_validation",
                                          "recuperation_decalages_xml", "effectifs", "corrigees")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
