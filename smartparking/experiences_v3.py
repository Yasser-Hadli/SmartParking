"""Phase 3 — expériences V3 sur P001–P100 (états XML officiels), Train -> Validation. Test jamais lu.

Protocole FIXÉ AVANT TOUT RÉSULTAT (ne pas modifier après avoir vu les chiffres) :

1. Données : sélections annotations/v3/selection_train.csv (141 images) et selection_valid.csv (50 images),
   vignettes découpées dans les images PKLot ORIGINALES 1280×720 ; état XML absent = place exclue.
2. Variantes : voir CONFIGS (résolution 640/1280, HOG / LBP / HOG+LBP, découpage rectangulaire ou redressé,
   masque elliptique, descripteurs « fond » = écart au parking vide, seuls ou ajoutés à HOG+LBP).
3. Classifieur commun : StandardScaler + LinearSVC (classifier.make_pipeline), le normaliseur étant ajusté
   dans chaque pli sur la seule partie entraînement.
4. Choix de C : validation croisée StratifiedGroupKFold(5, shuffle, random_state=20261225) groupée par
   date, sur Train seulement ; critère = F1 macro moyen des plis ; égalité -> C le plus petit.
5. Comparaison : chaque variante, réentraînée sur tout Train avec son C, est mesurée sur Validation.
   Règle de choix : F1 macro Validation maximal ; parmi les variantes dont la différence avec la meilleure
   n'est PAS significative (McNemar exact, p >= 0,05), on retient la plus simple (complexité croissante :
   +1 rééchantillonnage 640, +1 redressement, +1 masque, +1 fond vide ; puis dimension la plus petite).
6. Seuil et classe « incertaine » de la variante retenue, choisis sur les scores HORS PLI de Train :
   seuil t = F1 macro hors pli maximal (grille pas 0,05) ; marge m = plus petite marge telle que
   l'exactitude hors pli des décisions |score - t| >= m atteigne 99,5 %, plafonnée à 10 % d'incertaines.
   La Validation mesure ensuite ces choix sans les modifier.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedGroupKFold

from smartparking import dataset_v3 as D
from smartparking.classifier import SEED, make_pipeline, metrics, versions

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "v3"
C_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
THRESHOLD_GRID = tuple(float(t) for t in np.round(np.arange(-1.0, 1.0 + 1e-9, 0.05), 2))
MARGIN_GRID = tuple(float(m) for m in np.round(np.arange(0.0, 1.5 + 1e-9, 0.05), 2))
TARGET_DECIDED_ACCURACY = 0.995
MAX_UNCERTAIN = 0.10

# (nom, résolution, découpage, masque | 'fond', descripteur, complexité)
CONFIGS = (
    ("hog_lbp_1280", "1280", "bbox", "plain", "hog_lbp", 0),
    ("hog_1280", "1280", "bbox", "plain", "hog", 0),
    ("lbp_1280", "1280", "bbox", "plain", "lbp", 0),
    ("hog_lbp_640", "640", "bbox", "plain", "hog_lbp", 1),
    ("hog_640", "640", "bbox", "plain", "hog", 1),
    ("lbp_640", "640", "bbox", "plain", "lbp", 1),
    ("hog_lbp_ellipse_1280", "1280", "bbox", "ellipse", "hog_lbp", 1),
    ("hog_lbp_redresse_1280", "1280", "redresse", "plain", "hog_lbp", 1),
    ("hog_lbp_redresse_ellipse_1280", "1280", "redresse", "ellipse", "hog_lbp", 2),
    ("hog_lbp_ellipse_640", "640", "bbox", "ellipse", "hog_lbp", 2),
    ("hog_lbp_redresse_640", "640", "redresse", "plain", "hog_lbp", 2),
    ("hog_lbp_redresse_ellipse_640", "640", "redresse", "ellipse", "hog_lbp", 3),
    ("fond_1280", "1280", "-", "fond", "fond", 1),
    ("hog_lbp_fond_1280", "1280", "bbox", "plain+fond", "hog_lbp+fond", 1),
)


def mcnemar_exact(y, a, b) -> float:
    ea, eb = a != y, b != y
    n01, n10 = int((ea & ~eb).sum()), int((~ea & eb).sum())
    return 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)


def _fit_score(X, y, tr, te, c):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe = make_pipeline(c).fit(X[tr], y[tr])
    conv = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return pipe.decision_function(X[te]).astype(np.float32), conv


def cross_validate(X, y, groups, folds, n_jobs: int) -> dict:
    out = {}
    for c in C_GRID:
        res = Parallel(n_jobs=n_jobs)(delayed(_fit_score)(X, y, tr, te, c) for tr, te in folds)
        oof = np.empty(len(y), np.float32)
        f1s = []
        for (tr, te), (s, _) in zip(folds, res):
            oof[te] = s
            f1s.append(metrics(y[te], (s > 0).astype(int))["f1_macro"])
        out[c] = dict(f1_macro_moyen=float(np.mean(f1s)), f1_macro_ecart_type=float(np.std(f1s)),
                      plis=[round(v, 5) for v in f1s], converge=all(cv for _, cv in res), oof=oof)
    return out


def cached_cv(path: Path, X, y, groups, folds, n_jobs: int) -> dict:
    """Validation croisée d'une variante, mise en cache (reprise possible après interruption)."""
    if path.exists():
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        return {float(c): dict(meta[str(c)], oof=z[f"oof_{i}"]) for i, c in enumerate(C_GRID)}
    cv = cross_validate(X, y, groups, folds, n_jobs)
    meta = {str(c): {k: v for k, v in cv[c].items() if k != "oof"} for c in C_GRID}
    np.savez(path, meta=json.dumps(meta), **{f"oof_{i}": cv[c]["oof"] for i, c in enumerate(C_GRID)})
    return cv


def choose_c(cv: dict) -> float:
    best = max(v["f1_macro_moyen"] for v in cv.values())
    return min(c for c, v in cv.items() if v["f1_macro_moyen"] >= best - 1e-12)


def threshold_and_margin(scores: np.ndarray, y: np.ndarray) -> dict:
    f1 = {t: metrics(y, (scores > t).astype(int))["f1_macro"] for t in THRESHOLD_GRID}
    best = max(f1.values())
    t = min((v for v in THRESHOLD_GRID if f1[v] >= best - 1e-12), key=abs)
    rows = []
    chosen = None
    for m in MARGIN_GRID:
        decided = np.abs(scores - t) >= m
        frac_unc = 1 - decided.mean()
        acc = float(((scores[decided] > t).astype(int) == y[decided]).mean()) if decided.any() else 1.0
        rows.append(dict(marge=m, part_incertaines=round(float(frac_unc), 4), exactitude_decidees=round(acc, 5)))
        if frac_unc > MAX_UNCERTAIN:
            break
        chosen = m
        if acc >= TARGET_DECIDED_ACCURACY:
            break
    return dict(seuil=t, f1_macro_hors_pli_au_seuil=f1[t], marge=chosen, courbe_marge=rows)


def uncertain_eval(scores, y, t, m) -> dict:
    decided = np.abs(scores - t) >= m
    pred = (scores > t).astype(int)
    err = pred != y
    return dict(part_incertaines=float(1 - decided.mean()),
                exactitude_decidees=float((pred[decided] == y[decided]).mean()),
                erreurs_totales=int(err.sum()), erreurs_parmi_decidees=int((err & decided).sum()),
                part_erreurs_captees_en_incertain=float((err & ~decided).sum() / max(err.sum(), 1)))


def per_group(y, pred, keys) -> dict:
    return {str(k): dict(n=int((keys == k).sum()), accuracy=round(float((pred[keys == k] == y[keys == k]).mean()), 5))
            for k in sorted(set(keys.tolist()))}


def load_variant(split, res, crop, mask, images_root, xml_root, cache, background):
    if mask == "fond":
        return D.load_or_build(split, images_root, xml_root, cache, "1280", "-", "fond", background=background)
    if mask == "plain+fond":
        a = D.load_or_build(split, images_root, xml_root, cache, res, crop, "plain")
        b = D.load_or_build(split, images_root, xml_root, cache, "1280", "-", "fond", background=background)
        return D.SplitData(np.hstack([a.X, b.X]), a.y, a.image, a.date, a.place, a.meteo, a.heure)
    return D.load_or_build(split, images_root, xml_root, cache, res, crop, mask)


def columns(X, descriptor):
    if descriptor in ("fond", "hog_lbp+fond"):
        return X
    return D.select_columns(X, descriptor)


def prebuild(images_root, xml_root, cache, background, n_jobs):
    jobs = [(s, r, c, m) for s in ("train", "valid") for r in ("1280", "640")
            for c in ("bbox", "redresse") for m in ("plain", "ellipse")]
    Parallel(n_jobs=n_jobs)(delayed(D.load_or_build)(s, images_root, xml_root, cache, r, c, m) for s, r, c, m in jobs)
    for s in ("train", "valid"):
        D.load_or_build(s, images_root, xml_root, cache, "1280", "-", "fond", background=background)


def extraction_ms(images_root, res, crop, mask, background) -> float:
    """Temps d'extraction des descripteurs par place (ms), sur 3 images Validation, après chauffe."""
    allowed, _ = D.load_allowed_dates()
    files = D.index_files(images_root, ".jpg", allowed)
    names = [r["image"] for r in D.load_selection("valid")[:3]]
    imgs = [D.read_bgr(files[n]) for n in names]
    cfg = D.make_config(res if mask != "fond" else "1280")
    def run(img):
        if mask in ("fond",):
            from smartparking.geometrie_v3 import gradient, local_ratio
            return D.background_features(img, local_ratio(background), gradient(background), D.polygon_masks(cfg))
        crops = D.crop_regions(D.to_resolution(img, res), cfg, crop)
        return D.describe(crops, "plain" if mask == "plain+fond" else mask)
    run(imgs[0])
    t0 = time.perf_counter()
    for im in imgs:
        run(im)
    return (time.perf_counter() - t0) / (len(imgs) * 100) * 1000


def run(images_root: Path, xml_root: Path, cache: Path, n_jobs: int = 6) -> dict:
    background = cv2.imread(str(ROOT / "models" / "v3" / "fond_vide_1280.png"))
    if background is None:
        raise FileNotFoundError("models/v3/fond_vide_1280.png absent : lancer d'abord smartparking.geometrie_v3")
    t_start = time.perf_counter()
    prebuild(images_root, xml_root, cache, background, n_jobs)
    ref_tr = D.load_or_build("train", images_root, xml_root, cache, "1280", "bbox", "plain")
    ref_va = D.load_or_build("valid", images_root, xml_root, cache, "1280", "bbox", "plain")
    y, groups, yv = ref_tr.y.astype(int), ref_tr.date, ref_va.y.astype(int)
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(ref_tr.X, y, groups))
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te]), "une date dans deux plis"
    results, preds, oofs = [], {}, {}
    for name, res, crop, mask, desc, cx in CONFIGS:
        tr = load_variant("train", res, crop, mask, images_root, xml_root, cache, background)
        va = load_variant("valid", res, crop, mask, images_root, xml_root, cache, background)
        for a, b in ((tr, ref_tr), (va, ref_va)):   # mêmes lignes, même ordre pour toutes les variantes
            assert np.array_equal(a.y, b.y) and np.array_equal(a.image, b.image) and np.array_equal(a.place, b.place)
        Xt, Xv = columns(tr.X, desc), columns(va.X, desc)
        folds_key = hashlib.sha256(np.concatenate([te for _, te in folds]).tobytes()).hexdigest()[:10]
        cv = cached_cv(Path(cache) / f"cv_{name}_{folds_key}.npz", Xt, y, groups, folds, n_jobs)
        c = choose_c(cv)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            t0 = time.perf_counter()
            pipe = make_pipeline(c).fit(Xt, y)
            fit_s = time.perf_counter() - t0
        sv = pipe.decision_function(Xv)
        pv = (sv > 0).astype(int)
        preds[name], oofs[name] = pv, (cv[c]["oof"], sv, pipe)
        m = metrics(yv, pv)
        results.append(dict(
            nom=name, resolution=res, decoupage=crop, masque=mask, descripteur=desc, complexite=cx,
            dimension=int(Xt.shape[1]), C=c, C_en_borne=c in (C_GRID[0], C_GRID[-1]),
            cv={str(k): {kk: vv for kk, vv in v.items() if kk != "oof"} for k, v in cv.items()},
            cv_f1_macro=cv[c]["f1_macro_moyen"], cv_f1_ecart_type=cv[c]["f1_macro_ecart_type"],
            converge=bool(cv[c]["converge"]) and not any(issubclass(w.category, ConvergenceWarning) for w in caught),
            fit_s=round(fit_s, 2), valid=m,
            valid_par_rangee=per_group(yv, pv, np.array([D.row_of(p) for p in va.place])),
            valid_par_meteo=per_group(yv, pv, va.meteo),
            valid_par_tranche_horaire=per_group(yv, pv, np.where(va.heure < 9, "avant 9 h",
                                                 np.where(va.heure < 16, "9 h-16 h", "16 h et après"))),
            extraction_ms_par_place=round(extraction_ms(images_root, res, crop, mask, background), 3),
        ))
        print(f"{name:32s} C={c:g} CV F1={cv[c]['f1_macro_moyen']:.4f} Valid acc={m['accuracy']:.4f} "
              f"F1={m['f1_macro']:.4f}", flush=True)
    best = max(results, key=lambda r: r["valid"]["f1_macro"])
    for r in results:
        r["p_mcnemar_vs_meilleure"] = mcnemar_exact(yv, preds[r["nom"]], preds[best["nom"]])
    eligible = [r for r in results if r["nom"] == best["nom"] or r["p_mcnemar_vs_meilleure"] >= 0.05]
    chosen = min(eligible, key=lambda r: (r["complexite"], r["dimension"], -r["valid"]["f1_macro"]))
    oof, sv, _ = oofs[chosen["nom"]]
    tm = threshold_and_margin(oof, y)
    pv_t = (sv > tm["seuil"]).astype(int)
    summary = dict(
        date=datetime.now(timezone.utc).isoformat(timespec="seconds"), graine=SEED, versions=versions(),
        protocole=__doc__.strip(), c_grid=list(C_GRID),
        effectifs=dict(train=int(len(y)), train_occupees=int(y.sum()), valid=int(len(yv)), valid_occupees=int(yv.sum()),
                       train_dates=int(len(set(groups))), valid_dates=int(len(set(ref_va.date))),
                       images_train=int(len(set(ref_tr.image))), images_valid=int(len(set(ref_va.image)))),
        plis=[dict(n_train=int(len(a)), n_test=int(len(b)), dates_test=sorted(set(groups[b].tolist()))) for a, b in folds],
        meilleure_valid=best["nom"], retenue=chosen["nom"],
        eligibles_non_significativement_differentes=[r["nom"] for r in eligible],
        seuil_et_marge=tm,
        valid_retenue_au_seuil=metrics(yv, pv_t),
        valid_retenue_incertaines=uncertain_eval(sv, yv, tm["seuil"], tm["marge"]),
        duree_totale_s=round(time.perf_counter() - t_start, 1),
        resultats=results,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "experiences_v3.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float) + "\n",
                                             encoding="utf-8")
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Expériences V3 (Train -> Validation, Test jamais lu)")
    ap.add_argument("--images-root", type=Path, required=True)
    ap.add_argument("--xml-root", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(argv)
    s = run(a.images_root, a.xml_root, a.cache, a.jobs)
    print(json.dumps({k: s[k] for k in ("effectifs", "meilleure_valid", "retenue",
                                        "eligibles_non_significativement_differentes", "valid_retenue_au_seuil",
                                        "valid_retenue_incertaines")}, ensure_ascii=False, indent=1, default=float))
    print("seuil", s["seuil_et_marge"]["seuil"], "marge", s["seuil_et_marge"]["marge"])


if __name__ == "__main__":
    main()
