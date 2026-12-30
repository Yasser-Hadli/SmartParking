"""Phase 4 — modèle V3 gelé : variante retenue en Phase 3, réentraînée sur Train, puis calibrations.

Toutes les décisions ci-dessous sont prises sur Train ; la Validation ne fait que mesurer (sauf la
calibration de la qualité, choisie sur des images Validation DÉGRADÉES artificiellement, documentée).
Le Test n'est jamais lu.

1. Modèle : StandardScaler + LinearSVC (C de la Phase 3) ajusté sur toutes les vignettes Train P001–P100.
2. Incertitude : seuil et marge de la Phase 3 (scores hors pli de Train). Pour les places 'estimee'
   (P101+), un désaccord avec le signal « fond vide » rend la place « incertaine ».
3. Cadrage : contrôle V3 (ORB 1280×720 + CLAHE, masque = les 256 places), choisi sur la sélection Train
   (prototype : 135/141 acceptées contre 89 avec le contrôle V2 en 640×640) ; taux mesuré sur Train et
   Validation, et refus vérifié sur des déplacements synthétiques.
4. Qualité : avertissement sous le 1er centile des images Train ; refus au niveau de dégradation
   (flou gaussien, assombrissement, perte de contraste) à partir duquel l'exactitude Validation
   P001–P100 perd plus de 2 points.
5. Pseudo-annotation P101+ (étude) : sur les images Train, places 'estimee' décidées par le SVM (hors marge)
   ET confirmées par le signal « fond vide » -> pseudo-étiquettes ; modèle augmenté adopté SEULEMENT si
   l'exactitude Validation P001–P100 n'est pas significativement dégradée (McNemar p >= 0,05 ou meilleure)
   et si la part d'« incertaines » sur les places estimées (Validation) baisse. Les pseudo-étiquettes ne
   sont jamais présentées comme une vérité terrain.
6. Fiabilité fonctionnelle des places estimées (règle fixée avant calcul) : sur les images de la sélection
   Train, taux d'accord par place entre la décision du SVM (modèle XML seul) et le signal « fond vide ».
   Référence = places vérifiées, avec les scores HORS PLI de la Phase 3 (jamais vus à l'entraînement).
   Une place estimée dont l'accord est inférieur au 5e centile des places vérifiées devient « non_fiable »
   (motif enregistré). Les taux sont ensuite mesurés sur Validation avec le modèle final.
7. Robustesse géométrique (indicateur) : exactitude Validation P001–P100 quand les polygones XML sont
   décalés volontairement (quart de largeur, quart et demi-hauteur), ordre de grandeur des erreurs que le
   contrôle automatique ne détecte pas.
8. Gel : empreintes SHA-256 du pipeline, du fond vide, de l'image de référence et de la configuration.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import joblib
import numpy as np

from smartparking import dataset_v3 as D
from smartparking import pipeline_v3 as P
from smartparking.classifier import SEED, make_pipeline, metrics, sha256, versions
from smartparking.experiences_v3 import mcnemar_exact, uncertain_eval
from smartparking.pklot_raw import load_allowed_dates

ROOT = Path(__file__).resolve().parents[1]
EXPERIENCES = ROOT / "docs" / "figures" / "v3" / "experiences_v3.json"
AUDIT = ROOT / "annotations" / "v3" / "geometrie_auto" / "audit_rapport.json"
MODELS = ROOT / "models" / "v3"
BLUR = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
DARK = (1.0, 0.6, 0.4, 0.3, 0.2, 0.12)
FLAT = (1.0, 0.6, 0.4, 0.25, 0.15)
MAX_DROP = 0.02


def _log(msg: str) -> None:
    """Journal d'avancement horodaté (visible en direct dans le fichier de log)."""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _variant(exp: dict) -> dict:
    r = next(x for x in exp["resultats"] if x["nom"] == exp["retenue"])
    return dict(nom=r["nom"], resolution=r["resolution"], decoupage=r["decoupage"], masque=r["masque"],
                descripteur=r["descripteur"], dimension=r["dimension"], C=r["C"])


def _variant_data(split, v, images_root, xml_root, cache, background):
    from smartparking.experiences_v3 import columns, load_variant
    d = load_variant(split, v["resolution"], v["decoupage"], v["masque"], images_root, xml_root, cache, background)
    return columns(d.X, v["descripteur"]), d


def _images(split: str, images_root: Path):
    allowed, _ = load_allowed_dates()
    files = D.index_files(images_root, ".jpg", allowed)
    return [(r["image"], files[r["image"]]) for r in D.load_selection(split)]


def _labels(split, xml_root):
    allowed, _ = load_allowed_dates()
    xmls = D.index_files(xml_root, ".xml", allowed)
    places = D.load_places()
    return {r["image"]: D.xml_labels(xmls[r["image"]], places) for r in D.load_selection(split)}


# -------------------------------------------------------------------------- cadrage
def framing_rate(model: P.ModelV3, images) -> dict:
    ok, refus, shifts = 0, [], []
    for name, path in images:
        img, _ = P.normalize_input(D.read_bgr(path))
        try:
            _, rep = P.align(model.reference, img, model.places)
            ok += 1
            shifts.append(rep["max_corner_shift_px"])
        except P.ImageRejetee as exc:
            refus.append(dict(image=name, raison=exc.message))
    return dict(acceptees=ok, total=len(images), taux=ok / len(images), refus=refus,
                deplacement_corrige_px=dict(median=float(np.median(shifts)), max=float(np.max(shifts))) if shifts else None)


def framing_negatives(model: P.ModelV3, images) -> dict:
    """Caméras déplacées synthétiques (sur 10 images Train acceptées) : doivent être refusées."""
    cases = dict(translation_50px=(50, 0, 0), translation_30px=(0, 30, 0), rotation_3deg=(0, 0, 3),
                 zoom_x2=None)
    out = {}
    for name, tf in cases.items():
        refused = 0
        for _, path in images[:10]:
            img, _ = P.normalize_input(D.read_bgr(path))
            if tf is None:
                img = cv2.resize(img[180:540, 320:960], (1280, 720), interpolation=cv2.INTER_LINEAR)
            else:
                m = cv2.getRotationMatrix2D((640, 360), tf[2], 1.0)
                m[:, 2] += tf[:2]
                img = cv2.warpAffine(img, m, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
            try:
                P.align(model.reference, img, model.places)
            except P.ImageRejetee:
                refused += 1
        out[name] = dict(refusees=refused, total=min(10, len(images)))
    return out


# -------------------------------------------------------------------------- qualité
def _degrade(img, kind, level):
    if kind == "flou":
        return img if level == 0 else cv2.GaussianBlur(img, (0, 0), level)
    if kind == "sombre":
        return np.clip(img.astype(np.float32) * level, 0, 255).astype(np.uint8)
    m = img.reshape(-1, 3).mean(0)
    return np.clip(m + (img.astype(np.float32) - m) * level, 0, 255).astype(np.uint8)


def quality_calibration(model: P.ModelV3, images_root: Path, xml_root: Path) -> dict:
    allowed, _ = load_allowed_dates()
    files = D.index_files(images_root, ".jpg", allowed)
    from smartparking.geometrie_v3 import _table
    train_rows = _table("train")
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(train_rows), size=min(600, len(train_rows)), replace=False)
    tm = [P.quality_metrics(D.read_bgr(files[train_rows[i]["image"]])) for i in sorted(pick)]
    p1 = {k: float(np.quantile([m[k] for m in tm], 0.01)) for k in ("luminosite", "contraste", "nettete")}
    labels = _labels("valid", xml_root)
    vimgs = _images("valid", images_root)
    verified = [p for p in model.places if p.fiabilite == "verifiee"]
    inc = model.info_partiel["incertitude"]
    curves = {}
    for kind, levels, metric in (("flou", BLUR, "nettete"), ("sombre", DARK, "luminosite"),
                                 ("contraste", FLAT, "contraste")):
        rows = []
        for lv in levels:
            ys, ps, ms = [], [], []
            for name, path in vimgs:
                img = _degrade(D.read_bgr(path), kind, lv)
                ms.append(P.quality_metrics(img)[metric])
                X, _ = P.describe_places(img, verified, model.info_partiel["variante"], model.background_ratio,
                                         model.background_grad)
                s = model.pipeline.decision_function(X)
                for lab, sc in zip(labels[name], s):
                    if lab is not None:
                        ys.append(lab)
                        ps.append(int(sc > inc["seuil"]))
            acc = float((np.array(ys) == np.array(ps)).mean())
            rows.append(dict(niveau=lv, metrique_mediane=float(np.median(ms)), metrique_min=float(np.min(ms)),
                             exactitude=acc))
        base = rows[0]["exactitude"]
        bad = [r for r in rows if r["exactitude"] < base - MAX_DROP]
        reject = bad[0]["metrique_mediane"] if bad else None
        curves[kind] = dict(metrique=metric, courbe=rows, seuil_rejet=reject)
    seuils = {}
    for kind, c in curves.items():
        m = c["metrique"]
        rej = c["seuil_rejet"]
        warn = p1[m] if rej is None or p1[m] > rej else None
        seuils[m] = dict(rejet=rej, avertissement=warn)
    return dict(train_centile_1=p1, n_images_train=len(tm), degradations_validation=curves, seuils=seuils,
                regle="avertissement < 1er centile Train ; rejet = niveau médian où l'exactitude Validation perd > 2 points")


# -------------------------------------------------------------------------- pseudo-étiquettes
def estimated_scores(model: P.ModelV3, pipe, images) -> tuple[np.ndarray, np.ndarray, list]:
    est = [p for p in model.places if p.fiabilite == "estimee"]
    Xs, sig = [], []
    for name, path in images:
        img, _ = P.normalize_input(D.read_bgr(path))
        try:
            img, _ = P.align(model.reference, img, model.places)
        except P.ImageRejetee:
            pass
        X, _ = P.describe_places(img, est, model.info_partiel["variante"], model.background_ratio, model.background_grad)
        Xs.append(X)
        sig.append(P.background_signal(img, est, model.background_ratio))
    return np.vstack(Xs), np.concatenate(sig), est


def pseudo_label_study(model, Xt, yt, Xv, yv, images_root) -> dict:
    inc = model.info_partiel["incertitude"]
    t, m, g = inc["seuil"], inc["marge"], inc["seuil_signal_fond"]
    Xe_tr, sig_tr, est = estimated_scores(model, model.pipeline, _images("train", images_root))
    s = model.pipeline.decision_function(Xe_tr)
    decided = np.abs(s - t) >= m
    svm_occ, fond_occ = s > t, sig_tr > g
    keep = decided & (svm_occ == fond_occ)
    yp = svm_occ[keep].astype(int)
    aug = make_pipeline(model.info_partiel["variante"]["C"]).fit(np.vstack([Xt, Xe_tr[keep]]), np.concatenate([yt, yp]))
    base_v = (model.pipeline.decision_function(Xv) > t).astype(int)
    aug_v = (aug.decision_function(Xv) > t).astype(int)
    Xe_va, sig_va, _ = estimated_scores(model, model.pipeline, _images("valid", images_root))
    def unc(pipe):
        sc = pipe.decision_function(Xe_va)
        st = np.array(P.states(sc, t, m))
        dec = st != "incertaine"
        agree = (sc > t) == (sig_va > g)
        return dict(part_incertaines_marge=float(1 - dec.mean()),
                    accord_svm_fond=float(agree.mean()),
                    part_incertaines_apres_regle_accord=float(1 - (dec & agree).mean()))
    mb, ma = metrics(yv, base_v), metrics(yv, aug_v)
    p = mcnemar_exact(yv, aug_v, base_v)
    ub, ua = unc(model.pipeline), unc(aug)
    adopt = (ma["accuracy"] >= mb["accuracy"] or p >= 0.05) and ua["part_incertaines_apres_regle_accord"] < ub["part_incertaines_apres_regle_accord"]
    return dict(n_vignettes_estimees_train=int(len(s)), n_pseudo_etiquettes=int(keep.sum()),
                part_retenue=float(keep.mean()), pseudo_occupees=int(yp.sum()),
                valid_p001_p100_base=mb, valid_p001_p100_augmente=ma, p_mcnemar=p,
                estimees_valid_base=ub, estimees_valid_augmente=ua, adopte=bool(adopt),
                mise_en_garde=("Les pseudo-étiquettes viennent du modèle et du signal « fond vide » : la mesure "
                               "d'accord sur les places estimées n'est pas indépendante de ces sources."),
                _aug=aug, _keep=(Xe_tr[keep], yp))


# -------------------------------------------------------------------------- fiabilité fonctionnelle
AGREEMENT_QUANTILE = 0.05


def verified_oof_agreement(model, dt, cache: Path, inc: dict, images_root: Path) -> dict:
    """Accord par place vérifiée (Train) entre score SVM hors pli et signal « fond vide »."""
    exp = json.loads(EXPERIENCES.read_text(encoding="utf-8"))
    name, c = exp["retenue"], model.info_partiel["variante"]["C"]
    cands = sorted(Path(cache).glob(f"cv_{name}_*.npz"))
    if len(cands) != 1:
        raise FileNotFoundError("Scores hors pli de la Phase 3 introuvables ou ambigus dans le cache.")
    from smartparking.experiences_v3 import C_GRID
    oof = np.load(cands[0])[f"oof_{C_GRID.index(c)}"]
    sig = _signal_verified(model, _images("train", images_root), dt)
    agree = (oof > inc["seuil"]) == (sig > inc["seuil_signal_fond"])
    return {pl: float(agree[dt.place == pl].mean()) for pl in sorted(set(dt.place.tolist()))}


def estimated_agreement(model, pipe, images, inc) -> dict:
    X, sig, est = estimated_scores(model, pipe, images)
    s = pipe.decision_function(X)
    agree = ((s > inc["seuil"]) == (sig > inc["seuil_signal_fond"])).reshape(len(images), len(est))
    occ = (s > inc["seuil"]).reshape(len(images), len(est))
    return {p.id: dict(accord=float(agree[:, k].mean()), part_occupee_svm=float(occ[:, k].mean()))
            for k, p in enumerate(est)}


def geometric_robustness(model, pipe, images_root, xml_root, inc) -> dict:
    labels = _labels("valid", xml_root)
    imgs = _images("valid", images_root)
    verified = [p for p in model.places if p.fiabilite == "verifiee"]
    out = {}
    for name, fx, fy in (("exact", 0, 0), ("0.25_largeur", 0.25, 0), ("0.25_hauteur", 0, 0.25), ("0.5_hauteur", 0, 0.5)):
        moved = []
        for p in verified:
            q = p.polygon.copy()
            q = q + [fx * np.ptp(q[:, 0]), fy * np.ptp(q[:, 1])]
            q[:, 0] = np.clip(q[:, 0], 0, 1279)
            q[:, 1] = np.clip(q[:, 1], 0, 719)
            moved.append(P.PlaceGeo(p.id, q, "verifiee"))
        ys, ps = [], []
        for n, path in imgs:
            X, _ = P.describe_places(D.read_bgr(path), moved, model.info_partiel["variante"], model.background_ratio,
                                     model.background_grad)
            for lab, sc in zip(labels[n], pipe.decision_function(X)):
                if lab is not None:
                    ys.append(lab)
                    ps.append(int(sc > inc["seuil"]))
        out[name] = metrics(np.array(ys), np.array(ps))["accuracy"]
    return out


# -------------------------------------------------------------------------- gel
def freeze(images_root: Path, xml_root: Path, cache: Path) -> dict:
    exp = json.loads(EXPERIENCES.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    _log("1/8 chargement des descripteurs Train et Validation (cache)")
    v = _variant(exp)
    background = cv2.imread(str(MODELS / "fond_vide_1280.png"))
    Xt, dt = _variant_data("train", v, images_root, xml_root, cache, background)
    Xv, dv = _variant_data("valid", v, images_root, xml_root, cache, background)
    yt, yv = dt.y.astype(int), dv.y.astype(int)
    _log("2/8 entraînement StandardScaler + LinearSVC sur Train")
    t0 = time.perf_counter()
    pipe = make_pipeline(v["C"]).fit(Xt, yt)
    fit_s = time.perf_counter() - t0
    tm = exp["seuil_et_marge"]
    inc = dict(seuil=tm["seuil"], marge=tm["marge"], seuil_signal_fond=audit["seuil_occupation_signal"],
               accord_fond_pour=["estimee"])
    model = P.ModelV3(pipe, {}, P.load_places_v3(), D.read_bgr(MODELS / "reference_1280.jpg"), background)
    model.info_partiel = dict(variante=v, incertitude=inc)
    # cadrage : choix du masque sur Train, mesure sur Validation
    tr_imgs, va_imgs = _images("train", images_root), _images("valid", images_root)
    _log("3/8 cadrage : taux d'acceptation Train et Validation, déplacements synthétiques")
    framing_train = framing_rate(model, tr_imgs)
    framing_valid = framing_rate(model, va_imgs)
    accepted_train = [x for x in tr_imgs if x[0] not in {r["image"] for r in framing_train["refus"]}]
    framing_neg = framing_negatives(model, accepted_train[::max(1, len(accepted_train) // 10)])
    # signal fond sur P001–P100 Validation : accord avec le SVM et exactitude quand ils s'accordent
    _log("4/8 accord SVM / fond vide sur P001–P100 (Validation)")
    sv = pipe.decision_function(Xv)
    allowed, _ = load_allowed_dates()
    sig_v = _signal_verified(model, va_imgs, dv)
    agree = (sv > inc["seuil"]) == (sig_v > inc["seuil_signal_fond"])
    pred_v = (sv > inc["seuil"]).astype(int)
    accord_verifiees = dict(accord=float(agree.mean()),
                            exactitude_si_accord=float((pred_v[agree] == yv[agree]).mean()),
                            exactitude_si_desaccord=float((pred_v[~agree] == yv[~agree]).mean()) if (~agree).any() else None,
                            exactitude_signal_fond_seul=float(((sig_v > inc["seuil_signal_fond"]).astype(int) == yv).mean()))
    _log("5/8 fiabilité fonctionnelle des places estimées (Train)")
    ver_agree = verified_oof_agreement(model, dt, cache, inc, images_root)
    agree_thr = float(np.quantile(list(ver_agree.values()), AGREEMENT_QUANTILE))
    est_train = estimated_agreement(model, pipe, tr_imgs, inc)
    disabled = {pid: (f"fiabilité fonctionnelle insuffisante : accord SVM / fond vide {100 * e['accord']:.0f} % "
                      f"des images Train (< {100 * agree_thr:.0f} %, 5e centile des places vérifiées)")
                for pid, e in est_train.items() if e["accord"] < agree_thr}
    for p in model.places:
        if p.id in disabled:
            p.fiabilite, p.motif = "non_fiable", disabled[p.id]
    _log("6/8 robustesse géométrique (Validation, polygones décalés)")
    robust = geometric_robustness(model, pipe, images_root, xml_root, inc)
    _log("7/8 calibration qualité (flou, luminosité, contraste)")
    quality = quality_calibration(model, images_root, xml_root)
    _log("8/8 étude de pseudo-étiquetage des places estimées")
    pseudo = pseudo_label_study(model, Xt, yt, Xv, yv, images_root)
    if pseudo["adopte"]:
        pipe = pseudo["_aug"]
    pseudo = {k: val for k, val in pseudo.items() if not k.startswith("_")}
    MODELS.mkdir(parents=True, exist_ok=True)
    pp = MODELS / "svm_pipeline.joblib"
    if pp.exists():
        raise FileExistsError(f"{pp} existe déjà : un modèle gelé n'est jamais écrasé.")
    _log("écriture du modèle gelé et de model_info.json")
    joblib.dump(pipe, pp)
    sv_final = pipe.decision_function(Xv)
    info = dict(
        version="v3", date=datetime.now(timezone.utc).isoformat(timespec="seconds"), graine=SEED, versions=versions(),
        variante=v, incertitude=inc, masque_cadrage="toutes_les_places",
        perimetre=dict(places=256, **{k: sum(1 for p in model.places if p.fiabilite == k)
                                      for k in ("verifiee", "estimee", "non_fiable")}),
        entrainement=dict(vignettes_train=int(len(yt)), occupees=int(yt.sum()), fit_s=round(fit_s, 2),
                          pseudo_etiquettes_ajoutees=pseudo["n_pseudo_etiquettes"] if pseudo["adopte"] else 0),
        validation_p001_p100=dict(au_seuil=metrics(yv, (sv_final > inc["seuil"]).astype(int)),
                                  incertitude=uncertain_eval(sv_final, yv, inc["seuil"], inc["marge"]),
                                  accord_svm_fond=accord_verifiees),
        cadrage=dict(methode=f"ORB {P.ORB_FEATURES_V3} points, CLAHE, 1280×720, masque = 256 places",
                     train=framing_train, validation=framing_valid, deplacements_synthetiques=framing_neg),
        qualite=quality, pseudo_etiquetage=pseudo,
        fiabilite_fonctionnelle=dict(seuil_accord=agree_thr, regle="5e centile de l'accord hors pli des places vérifiées (Train)",
                                     accord_verifiees_train_hors_pli=ver_agree, estimees_train=est_train,
                                     estimees_valid=estimated_agreement(model, pipe, va_imgs, inc),
                                     places_desactivees=disabled),
        robustesse_geometrique_valid=robust, phase3=str(EXPERIENCES.relative_to(ROOT)),
        geometrie=str(AUDIT.relative_to(ROOT)),
        pipeline_sha256=sha256(pp), fond_vide_sha256=sha256(MODELS / "fond_vide_1280.png"),
        reference_sha256=sha256(MODELS / "reference_1280.jpg"), configuration_sha256=sha256(P.CONFIG_256),
        test="non évalué : évaluation unique à lancer après accord explicite",
    )
    (MODELS / "model_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=float) + "\n",
                                            encoding="utf-8")
    _log("terminé")
    return info


def _signal_verified(model, images, d) -> np.ndarray:
    """Signal « fond vide » des vignettes Validation P001–P100, dans l'ordre de d (image, place)."""
    verified = [p for p in model.places if p.fiabilite == "verifiee"]
    idx = {p.id: k for k, p in enumerate(verified)}
    by_image = {}
    for name, path in images:
        img, _ = P.normalize_input(D.read_bgr(path))
        by_image[name] = P.background_signal(img, verified, model.background_ratio)
    return np.array([by_image[i][idx[pl]] for i, pl in zip(d.image, d.place)])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Gel du modèle V3 (Train seulement ; Test jamais lu)")
    ap.add_argument("--images-root", type=Path, required=True)
    ap.add_argument("--xml-root", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    a = ap.parse_args(argv)
    info = freeze(a.images_root, a.xml_root, a.cache)
    print(json.dumps({k: info[k] for k in ("variante", "incertitude", "masque_cadrage", "perimetre",
                                           "validation_p001_p100", "cadrage")}, ensure_ascii=False, indent=1,
                     default=float)[:6000])
    print(json.dumps(info["qualite"]["seuils"], ensure_ascii=False))
    print(json.dumps({k: v for k, v in info["pseudo_etiquetage"].items()
                      if k not in ("valid_p001_p100_base", "valid_p001_p100_augmente")}, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
