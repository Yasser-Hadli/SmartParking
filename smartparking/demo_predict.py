"""Démonstration complète : régions fixes -> HOG/LBP -> SVM gelé -> libre/occupée.

Aucune annotation COCO n'est lue : seules les images, configs/parking_auto.json,
models/svm_pipeline.joblib et models/model_info.json sont utilisés. Les couleurs sont
des prédictions du modèle, pas une vérité terrain : aucune accuracy n'est calculée ici.

Exemple :
    python -m smartparking.demo_predict --dataset demo_images --images IMG1 IMG2 --output artifacts/demo_predict_1
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from smartparking.classifier import load_pipeline, predict
from smartparking.demo_fixed import check_view
from smartparking.features import extract_features
from smartparking.localization import ClassifiedSpot, attach_predictions, extract_spots, load_config

GREEN, RED = (0, 170, 0), (0, 0, 220)  # BGR : 0 = libre, 1 = occupée


def classify_frame(reference: np.ndarray, image: np.ndarray, config, pipeline, mode: str,
                   appliquer_check_view: bool = True) -> dict[str, Any]:
    """Contrôle de cadrage puis classification ; lève ValueError si la vue est refusée.

    appliquer_check_view=False est réservé au diagnostic explicite : le contrôle est alors
    exécuté pour information seulement, son refus éventuel est rapporté mais ne bloque pas.
    """
    if appliquer_check_view:
        check: dict[str, Any] = check_view(reference, image)
    else:
        try:
            check = dict(check_view(reference, image), verdict_informatif="accepte")
        except ValueError as exc:
            check = dict(verdict_informatif="refuse", raison=str(exc))
    spots = extract_spots(image, config)
    t0 = time.perf_counter()
    X = extract_features([s.image for s in spots], mode=mode)
    t1 = time.perf_counter()
    y_pred = predict(pipeline, X)
    t2 = time.perf_counter()
    assert len(y_pred) == len(spots), "une prédiction par place attendue"
    classified = attach_predictions(spots, {s.id: int(lbl) for s, lbl in zip(spots, y_pred)})
    libres = sum(1 for s in classified if s.label == 0)
    return dict(check=check, spots=classified, libres=libres, occupees=len(classified) - libres,
                total=len(classified), extraction_s=t1 - t0, svm_s=t2 - t1)


def render(image: np.ndarray, spots: list[ClassifiedSpot], counts: dict[str, Any],
           modele: str | None = None, diagnostic: bool = False) -> np.ndarray:
    """Places colorées + bandeau : compteurs, temps et, si fourni, le modèle utilisé (mode, C)."""
    out = image.copy()
    for s in spots:
        x1, y1, x2, y2 = s.bbox
        color = GREEN if s.label == 0 else RED
        cv2.rectangle(out, (x1, y1), (x2 - 1, y2 - 1), color, 2)
        cv2.putText(out, s.id, (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, .33, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(out, s.id, (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, .33, (255, 255, 255), 1, cv2.LINE_AA)
    banner = np.full(((86 if modele else 64) + (26 if diagnostic else 0), out.shape[1], 3), 255, np.uint8)
    line1 = f"Libres : {counts['libres']}   Occupees : {counts['occupees']}   Total : {counts['total']}"
    line2 = (f"Descripteurs {counts['extraction_s'] * 1000:.1f} ms + SVM {counts['svm_s'] * 1000:.2f} ms "
             f"(vert = libre, rouge = occupee ; predictions, pas verite terrain)")
    cv2.putText(banner, line1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(banner, line2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, .42, (60, 60, 60), 1, cv2.LINE_AA)
    if modele:
        cv2.putText(banner, f"Modele : {modele}", (10, 74), cv2.FONT_HERSHEY_SIMPLEX, .42, (60, 60, 60), 1, cv2.LINE_AA)
    if diagnostic:
        cv2.putText(banner, "DIAGNOSTIC (check_view contourne) - pas une demonstration validee",
                    (10, banner.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, .55, RED, 2, cv2.LINE_AA)
    return np.vstack([banner, out])


def run(dataset: Path, config_path: Path, images: list[Path], output: Path, models: Path,
        ignorer_check_view_diagnostic: bool = False) -> dict[str, Any]:
    output = output.resolve()
    for protected in (Path("data").resolve(), dataset.resolve()):
        if output == protected or protected in output.parents:
            raise ValueError("Sortie dans des données protégées")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Dossier de sortie non vide : {output}")
    info = json.loads((models / "model_info.json").read_text(encoding="utf-8"))
    pipeline = load_pipeline(models / "svm_pipeline.joblib")
    config = load_config(config_path)
    reference = cv2.imread(str(dataset / config.reference_image), cv2.IMREAD_COLOR)
    if reference is None:
        raise ValueError("Image de référence illisible")
    modele = f"SVM lineaire, mode {info['mode']}, C={info['C']:g}"
    output.mkdir(parents=True, exist_ok=True)
    appliquer = not ignorer_check_view_diagnostic
    report = dict(mode=info["mode"], C=info["C"], config=str(config_path), check_view_applique=appliquer, images=[],
                  note="Aucune annotation COCO lue ; couleurs = predictions du modele.")
    for path in images:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        entry: dict[str, Any] = dict(image=str(path))
        if image is None:
            entry.update(statut="illisible")
        else:
            try:
                res = classify_frame(reference, image, config, pipeline, info["mode"], appliquer_check_view=appliquer)
            except ValueError as exc:
                entry.update(statut="refusee", check_view_applique=appliquer, raison=str(exc))
            else:
                stem = Path(path).stem.split("_jpg.rf.")[0]
                cv2.imwrite(str(output / f"{stem}_predictions.png"),
                            render(image, res["spots"], res, modele, diagnostic=not appliquer))
                entry.update(statut="acceptee" if appliquer else "diagnostic", check_view_applique=appliquer, libres=res["libres"], occupees=res["occupees"], total=res["total"],
                             extraction_ms=round(res["extraction_s"] * 1000, 2), svm_ms=round(res["svm_s"] * 1000, 3),
                             cadrage={k: v for k, v in res["check"].items() if k != "matrix"},
                             predictions={s.id: s.label for s in res["spots"]})
        report["images"].append(entry)
        summary = {k: v for k, v in entry.items() if k not in ("predictions", "cadrage")}
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    (output / "rapport.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", type=Path, default=Path("demo_images"))
    p.add_argument("--config", type=Path, default=Path("configs/parking_auto.json"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--images", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ignorer-check-view-diagnostic", action="store_true",
                   help="DIAGNOSTIC SEULEMENT : classe l'image même si check_view la refuse (désactivé par défaut)")
    a = p.parse_args(argv)
    run(a.dataset, a.config, a.images, a.output, a.models, a.ignorer_check_view_diagnostic)


if __name__ == "__main__":
    main()
