"""Evaluate all available labelled images; build a selected, auditable demo set."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import cv2

from smartparking import dataset_v3 as D, pipeline_ufpr04 as U, pipeline_v3 as P
from smartparking import ufpr04_sectors as S, final_demo as F

SOURCE = U.ROOT / 'annotations/ufpr04/selection_evaluation.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    cfg = S.load_config()
    sect = F.sector(cfg)
    ids = set(sect['regions'])
    model = U.load_model()
    entries = json.loads(SOURCE.read_text(encoding='utf-8'))['images']
    evaluated = []
    for entry in entries:
        path = U.ROOT / entry['image']
        if not path.is_file():
            evaluated.append({'source': entry['image'], 'statut': 'fichier_absent'})
            continue
        # Neither labels nor annotations are supplied to this inference call.
        result = U.analyse(D.read_bgr(path), model)
        report = P.report(result, entry['image'])
        # Ground truth is used only after inference, for selection/evaluation.
        labels = {f'P{int(k):03}': ('occupee' if v == 'occupied' else 'libre' if v == 'not occupied' else None)
                  for k, v in entry['labels'].items()}
        predictions = {p.id: p.etat for p in result.places}
        sector_labels = {k: labels.get(k) for k in sorted(ids)}
        sector_predictions = {k: predictions.get(k) for k in sorted(ids)}
        correct = result.statut == 'analysee' and all(sector_labels[k] in ('libre', 'occupee') and
                                                       sector_predictions[k] == sector_labels[k] for k in ids)
        errors = [k for k in sorted(ids) if sector_predictions[k] != sector_labels[k]] if result.statut == 'analysee' else []
        evaluated.append(dict(source=entry['image'], split=entry['split'], date=entry['date'],
                              meteo=entry['meteo'], sha256=digest(path), statut=result.statut,
                              raison=result.message, annotations=labels, predictions=predictions,
                              secteur_annotations=sector_labels, secteur_predictions=sector_predictions,
                              erreurs_secteur=errors, secteur_integralement_correct=correct,
                              bilan=report['bilan'], temps_ms=report['temps_ms']))
        print(entry['image'], result.statut, 'success' if correct else 'not selected', flush=True)
    # Prefer the independent demo split, then validation; avoid the training reference.
    candidates = [r for r in evaluated if r.get('secteur_integralement_correct') and r.get('split') != 'reference']
    def category(r):
        occupied = sum(v == 'occupee' for v in r['secteur_annotations'].values())
        return 0 if occupied <= 1 else 2 if occupied >= 7 else 1
    selected, dates = [], set()
    while len(selected) < min(10, len(candidates)):
        target = len(selected) % 3
        pool = [r for r in candidates if r not in selected]
        pool.sort(key=lambda r: (category(r) != target, r['date'] in dates, r['split'] != 'demo', r['date'], r['source']))
        row = pool[0]
        selected.append(row)
        dates.add(row['date'])
    F.DIRECTORY.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for index, row in enumerate(selected, 1):
        source = U.ROOT / row['source']
        filename = f'{index:02d}_{source.name}'
        dest = F.DIRECTORY / filename
        if dest.exists() and digest(dest) != row['sha256']:
            raise ValueError(f'Le fichier de destination existe avec un autre contenu : {dest}')
        if not dest.exists():
            shutil.copyfile(source, dest)
        manifest_rows.append(dict(fichier=filename, **row))
    summary = dict(description='Galerie présélectionnée : seuls les cas corrects sur les neuf places du secteur sont retenus ; ce n’est pas une estimation de performance.',
                   secteur=sect['nom'], places=sect['regions'], crop_xyxy=F.crop_bounds(cfg),
                   modele_sha256=digest(P.MODELS_V3 / 'svm_pipeline.joblib'), configuration_sha256=digest(U.CONFIG),
                   empreintes_ressources=F.fingerprints(),
                   nb_candidats=len(candidates), nb_selectionnes=len(selected), images=manifest_rows)
    (F.DIRECTORY / 'manifest.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (F.DIRECTORY / 'evaluation_generale.json').write_text(json.dumps({'description':'Tous les fichiers disponibles, y compris les refus et erreurs ; sélection après inférence.', 'images':evaluated}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'{len(selected)} selected / {len(candidates)} eligible / {len(evaluated)} total', flush=True)


if __name__ == '__main__':
    main()
