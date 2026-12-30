"""Évaluation finale UNIQUE sur le Test : V1, V2 et V3 sur les mêmes images, places et étiquettes.

PROTOCOLE FIXÉ ET COMMITÉ AVANT TOUTE LECTURE D'UNE ANNOTATION TEST (ne pas modifier après les résultats)
-----------------------------------------------------------------------------------------------------
Données
  - Images : TOUTES les images PKLot PUCPR originales (1280×720) dont la date (lue dans le NOM du fichier)
    appartient aux 6 dates Test du manifeste (2012-09-18, 09-28, 10-27, 10-29, 11-09, 11-11), et qui ont
    un XML. Aucune sélection, aucun tirage : pas de choix possible après coup.
  - Places : P001–P100 (correspondance officielle annotations/v3/correspondance_p001_p100_xml.csv).
  - Vérité : état XML officiel. Un état absent EXCLUT la place de cette image (jamais compté « libre »).

Systèmes (gelés, appelés par leur propre code, sans aucun réglage)
  - V1  : smartparking.demo_predict.classify_frame, configs/parking_auto.json, models/svm_pipeline.joblib.
  - V2  : smartparking.pipeline_v2.classify_frame_v2, configs/parking_v2_ajuste.json (= places P001–P100 de
          la « Version 2 » de l'application), models/v2/, seuil gelé.
  - V3  : smartparking.pipeline_v3.analyse, configs/parking_v3_256.json, models/v3/.
  - Analyse secondaire : V2 avec les boîtes de parking_auto.json (géométrie de son entraînement).
  V1 et V2 travaillent en 640×640 (format de leurs données) : l'image 1280×720 est réduite par
  cv2.resize(..., (640, 640), INTER_AREA). V3 travaille sur l'image 1280×720 d'origine.

Analyse principale (« classification », mêmes décisions pour tous)
  Le contrôle de cadrage de chaque système est exécuté et son verdict enregistré ; s'il refuse l'image,
  la prédiction est quand même calculée sur l'image non recalée (chemin « diagnostic » de chaque système),
  pour que les trois systèmes soient comparés sur exactement les mêmes couples (image, place).
  V3 « incertaine » : compté séparément et comme ERREUR dans la comparaison (choix conservateur).
Analyse secondaire (« système »)
  Seules les images acceptées par le contrôle de cadrage du système ; taux d'acceptation ; et
  intersection des images acceptées par les trois.

Statistiques
  - accuracy, précision / rappel / F1 (classe occupée), F1 classe libre, F1 macro, matrice [[VN, FP], [FN, VP]].
  - IC 95 % par bootstrap groupé par DATE (B = 10 000, graine 20261225, percentiles), pour chaque
    système et pour les différences appariées (V3 − V1, V3 − V2, V2 − V1). 6 dates : IC grossiers.
  - McNemar exact bilatéral sur les décisions appariées (V3/V1, V3/V2, V2/V1). Les décisions d'une même
    image ne sont pas indépendantes : les p-valeurs sont optimistes, à lire avec les IC par date.
  - Détail par date, par rangée, par météo (dossier PKLot), par tranche horaire ; temps par image.

Intégrité
  - Empreintes SHA-256 de tous les fichiers de V1, V2 et V3 avant ET après ; l'évaluation échoue si un
    fichier a changé. Les résultats vont dans docs/figures/v3/evaluation_test*.{json,csv.gz} ; aucun
    fichier de modèle ou de configuration n'est écrit.
  - Évaluation unique : refus si docs/figures/v3/evaluation_test.json existe déjà.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from smartparking import dataset_v3 as D
from smartparking.classifier import metrics, versions
from smartparking.experiences_v3 import mcnemar_exact

ROOT = Path(__file__).resolve().parents[1]
TEST_DATES = ("2012-09-18", "2012-09-28", "2012-10-27", "2012-10-29", "2012-11-09", "2012-11-11")
OUT = ROOT / "docs" / "figures" / "v3" / "evaluation_test.json"
OUT_DECISIONS = ROOT / "docs" / "figures" / "v3" / "evaluation_test_decisions.csv.gz"
SEED = 20261225
B = 10_000
SYSTEMS = ("V1", "V2", "V3")
SECONDARY = ("V2_boites_v1",)
PAIRS = (("V3", "V1"), ("V3", "V2"), ("V2", "V1"))
FROZEN = (
    "models/svm_pipeline.joblib", "models/model_info.json", "configs/parking_auto.json",
    "models/v2/svm_pipeline.joblib", "models/v2/model_info.json", "configs/parking_v2_ajuste.json",
    "configs/parking_complet.json",
    "models/v3/svm_pipeline.joblib", "models/v3/model_info.json", "models/v3/fond_vide_1280.png",
    "models/v3/reference_1280.jpg", "configs/parking_v3_256.json",
    "annotations/v3/correspondance_p001_p100_xml.csv", "data/experiment_v1/manifest.csv",
)
STEM = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})_(\d{2})$")


def fingerprints() -> dict[str, str]:
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FROZEN}


def test_files(images_root: Path, xml_root: Path, dates=TEST_DATES) -> tuple[list[tuple[str, Path, Path, str]], list[str]]:
    """(nom, image, xml, météo) pour toutes les images Test qui ont un XML ; et les images sans XML."""
    imgs, xmls = {}, {}
    for p in Path(images_root).rglob("*.jpg"):
        m = STEM.match(p.stem)
        if m and m.group(1) in dates:
            imgs.setdefault(p.stem, p)
    for p in Path(xml_root).rglob("*.xml"):
        m = STEM.match(p.stem)
        if m and m.group(1) in dates:
            xmls.setdefault(p.stem, p)
    rows = [(n, imgs[n], xmls[n], imgs[n].parent.parent.name) for n in sorted(imgs) if n in xmls]
    return rows, sorted(set(imgs) - set(xmls))


# ------------------------------------------------------------------------------- systèmes
def load_systems():
    from smartparking import pipeline_v3 as P
    from smartparking.app_demo import load_resources
    res = load_resources(ROOT)
    if res.pipeline_v2 is None or res.config_v2 is None:
        raise RuntimeError("V2 indisponible : " + (res.v2_error or res.config_v2_error))
    return res, P.load_model(), P


def run_systems(img1280: np.ndarray, res, model3, P) -> dict:
    from smartparking.demo_predict import classify_frame
    from smartparking.pipeline_v2 import classify_frame_v2
    img640 = cv2.resize(img1280, (640, 640), interpolation=cv2.INTER_AREA)
    out = {}
    t = time.perf_counter()
    r1 = classify_frame(res.reference, img640, res.config, res.pipeline, res.mode, appliquer_check_view=False)
    out["V1"] = dict(pred={s.id: int(s.label) for s in r1["spots"]}, accepte=r1["check"]["verdict_informatif"] == "accepte",
                     ms=(time.perf_counter() - t) * 1000)
    for name, cfg in (("V2", res.config_v2), ("V2_boites_v1", res.config)):
        t = time.perf_counter()
        r2 = classify_frame_v2(res.reference, img640, cfg, res.pipeline_v2, res.threshold_v2, appliquer_check_view=False)
        out[name] = dict(pred={s.id: int(s.label) for s in r2["spots"]}, score=r2["scores"],
                         accepte=r2["check"]["verdict_informatif"] == "accepte", ms=(time.perf_counter() - t) * 1000)
    t = time.perf_counter()
    r3 = P.analyse(img1280, model3, contourner_cadrage=True)
    if r3.statut != "analysee":
        raise RuntimeError(f"V3 n'a pas analysé l'image : {r3.message}")
    etat = {p.id: p.etat for p in r3.places}
    out["V3"] = dict(pred={k: (1 if v == "occupee" else 0 if v == "libre" else -1) for k, v in etat.items()},
                     score={p.id: p.score for p in r3.places}, accepte=r3.cadrage.get("verdict") == "accepte",
                     ms=(time.perf_counter() - t) * 1000)
    return out


# ------------------------------------------------------------------------------- statistiques
def counts(y, p) -> np.ndarray:
    """[VN, FP, FN, VP] ; une prédiction -1 (incertaine) compte comme erreur."""
    return np.array([((y == 0) & (p == 0)).sum(), ((y == 0) & (p != 0)).sum(),
                     ((y == 1) & (p != 1)).sum(), ((y == 1) & (p == 1)).sum()], dtype=np.int64)


def from_counts(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tn, fp, fn, tp = np.moveaxis(c, -1, 0).astype(float)
    acc = (tn + tp) / (tn + fp + fn + tp)
    f1_1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) > 0)
    f1_0 = np.divide(2 * tn, 2 * tn + fn + fp, out=np.zeros_like(tn), where=(2 * tn + fn + fp) > 0)
    return acc, (f1_0 + f1_1) / 2


def bootstrap_by_date(y, preds: dict, dates) -> dict:
    ud = sorted(set(dates))
    per = {s: np.stack([counts(y[dates == d], preds[s][dates == d]) for d in ud]) for s in preds}
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ud), size=(B, len(ud)))
    boot = {s: from_counts(per[s][idx].sum(1)) for s in preds}
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {s: dict(accuracy_ic95=ci(boot[s][0]), f1_macro_ic95=ci(boot[s][1])) for s in preds}
    for a, b in PAIRS:
        d_acc, d_f1 = boot[a][0] - boot[b][0], boot[a][1] - boot[b][1]
        out[f"{a}-{b}"] = dict(diff_accuracy_ic95=ci(d_acc), diff_f1_macro_ic95=ci(d_f1),
                               part_bootstrap_diff_acc_positive=float((d_acc > 0).mean()))
    return dict(dates=ud, B=B, graine=SEED, resultats=out)


def full_metrics(y, p) -> dict:
    m = metrics(y, np.where(p < 0, 1 - y, p))       # incertaine -> erreur (conservateur)
    m["incertaines"] = int((p < 0).sum())
    return m


def breakdown(y, preds, keys) -> dict:
    return {k: {s: dict(n=int((keys == k).sum()), accuracy=float(((preds[s] == y) & (keys == k)).sum() / max(1, (keys == k).sum())))
                for s in preds} for k in sorted(set(keys))}


def mcnemar_detail(y, a, b) -> dict:
    ea, eb = a != y, b != y
    return dict(erreurs_seulement_premier=int((ea & ~eb).sum()), erreurs_seulement_second=int((~ea & eb).sum()),
                p_exact=mcnemar_exact(y, a, b))


# ------------------------------------------------------------------------------- évaluation
def evaluate(images_root: Path, xml_root: Path, log=print, dates=TEST_DATES, out: Path = OUT,
             out_decisions: Path = OUT_DECISIONS, limit: int | None = None) -> dict:
    """dates/out/limit autres que par défaut : répétition à blanc sur Validation (jamais sur le Test)."""
    if out.exists():
        raise FileExistsError(f"{out} existe déjà : l'évaluation Test est unique et ne se relance pas.")
    before = fingerprints()
    files, missing_xml = test_files(images_root, xml_root, dates)
    files = files[:limit] if limit else files
    res, model3, P = load_systems()
    places = D.load_places()
    pid = [p.place_id for p in places]
    rows, timing, accept = [], {s: [] for s in SYSTEMS + SECONDARY}, {s: {} for s in SYSTEMS + SECONDARY}
    excluded = 0
    t0 = time.perf_counter()
    for k, (name, img_path, xml_path, meteo) in enumerate(files):
        labels = D.xml_labels(xml_path, places)
        img = D.read_bgr(img_path)
        if img.shape[:2] != (720, 1280):
            raise ValueError(f"{name} : taille inattendue {img.shape}")
        sysres = run_systems(img, res, model3, P)
        for s in sysres:
            timing[s].append(sysres[s]["ms"])
            accept[s][name] = sysres[s]["accepte"]
        for p, y in zip(pid, labels):
            if y is None:
                excluded += 1
                continue
            rows.append(dict(image=name, date=name[:10], heure=int(name[11:13]), meteo=meteo, place=p,
                             rangee=D.row_of(p), y=int(y), **{s: sysres[s]["pred"][p] for s in sysres},
                             score_V2=sysres["V2"]["score"][p], score_V3=sysres["V3"]["score"][p],
                             **{f"cadrage_{s}": int(sysres[s]["accepte"]) for s in sysres}))
        if (k + 1) % 25 == 0 or k + 1 == len(files):
            el = time.perf_counter() - t0
            log(f"[{datetime.now().strftime('%H:%M:%S')}] {k + 1}/{len(files)} images, "
                f"reste ≈ {el / (k + 1) * (len(files) - k - 1) / 60:.0f} min")
    after = fingerprints()
    if after != before:
        raise RuntimeError("Un fichier gelé a changé pendant l'évaluation : " +
                           ", ".join(f for f in before if before[f] != after[f]))
    cols = list(rows[0])
    arr = {c: np.array([r[c] for r in rows]) for c in cols}
    y, dates = arr["y"], arr["date"]
    preds = {s: arr[s] for s in SYSTEMS}
    allp = {s: arr[s] for s in SYSTEMS + SECONDARY}
    hour_band = np.where(arr["heure"] < 9, "avant 9 h", np.where(arr["heure"] < 16, "9 h-16 h", "16 h et après"))
    principal = {s: full_metrics(y, allp[s]) for s in allp}
    by_date = {d: {s: full_metrics(y[dates == d], allp[s][dates == d]) for s in allp} for d in sorted(set(dates))}
    systeme = {}
    for s in allp:
        ok = arr[f"cadrage_{s}"] == 1
        systeme[s] = dict(images_acceptees=int(sum(accept[s].values())), images_total=len(files),
                          metrics_images_acceptees=full_metrics(y[ok], allp[s][ok]) if ok.any() else None)
    inter = np.all([arr[f"cadrage_{s}"] == 1 for s in SYSTEMS], axis=0)
    result = dict(
        protocole=__doc__, date=datetime.now(timezone.utc).isoformat(timespec="seconds"), versions=versions(),
        empreintes_avant=before, empreintes_apres=after,
        donnees=dict(images_test=len(files), images_sans_xml=missing_xml, dates=sorted(set(dates)),
                     couples_image_place=len(files) * len(pid), exclus_etat_absent=excluded,
                     decisions_evaluees=int(len(y)), occupees=int(y.sum()), libres=int((y == 0).sum()),
                     images_par_date={d: int(len({r["image"] for r in rows if r["date"] == d})) for d in sorted(set(dates))}),
        principal=principal,
        bootstrap_par_date=bootstrap_by_date(y, preds, dates),
        mcnemar={f"{a}-{b}": mcnemar_detail(y, preds[a], preds[b]) for a, b in PAIRS},
        par_date=by_date, par_rangee=breakdown(y, allp, arr["rangee"]), par_meteo=breakdown(y, allp, arr["meteo"]),
        par_tranche_horaire=breakdown(y, allp, hour_band),
        systeme=systeme,
        intersection_acceptees_par_les_trois=dict(decisions=int(inter.sum()),
                                                  metrics={s: full_metrics(y[inter], allp[s][inter]) for s in allp}),
        temps_ms_par_image={s: dict(median=float(np.median(v)), p95=float(np.percentile(v, 95))) for s, v in timing.items()},
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_decisions, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Évaluation finale unique V1/V2/V3 sur le Test")
    ap.add_argument("--images-root", type=Path, required=True)
    ap.add_argument("--xml-test-root", type=Path, required=True)
    a = ap.parse_args(argv)
    r = evaluate(a.images_root, a.xml_test_root, log=lambda m: print(m, flush=True))
    print(json.dumps({k: r[k] for k in ("donnees", "mcnemar")}, ensure_ascii=False, indent=1, default=float))
    for s, m in r["principal"].items():
        print(s, f"acc={m['accuracy']:.4f} f1={m['f1_macro']:.4f} cm={m['matrice_confusion']} inc={m['incertaines']}")


if __name__ == "__main__":
    main()
