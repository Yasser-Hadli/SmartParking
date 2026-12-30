"""Produce an honest coverage comparison without reading image annotations."""
import json
from pathlib import Path
import cv2

from smartparking import dataset_v3 as D, pipeline_ufpr04 as U, pipeline_v3 as P, ufpr04_sectors as S

OUT = U.ROOT / 'docs/figures/ufpr04_secteurs'
SOURCES = ['2012-12-08_07_30_02.jpg', '2012-12-08_12_00_07.jpg', '2012-12-17_09_50_05.jpg']


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = S.load_config()
    sector_name = config['secteurs'][0]['nom']
    model = U.load_model()
    records = []
    for filename in SOURCES:
        img = D.read_bgr(U.ROOT / 'demo_images/ufpr04' / filename)
        result = U.analyse(img, model)
        row = {'image': filename, 'statut': result.statut, 'message': result.message}
        if result.statut == 'analysee':
            part = S.scope(result, config, sector_name)
            row['original_28'] = result.bilan()['toutes']
            row['secteur_9'] = part.bilan()['toutes']
            row['predictions_identiques_sur_secteur'] = all(
                (p.etat, p.score) == (q.etat, q.score)
                for p, q in zip(part.places, [p for p in result.places if p.id in {q.id for q in part.places}]))
            before = P.render(result, show_ids=True)
            after = S.render(part, sector_name, show_ids=True)
            cv2.imwrite(str(OUT / (Path(filename).stem + '_comparaison.jpg')), cv2.hconcat([before, after]))
        records.append(row)
    summary = {'description': 'À gauche les 28 régions d’origine ; à droite le secteur de 9 régions. Aucune nouvelle place et aucune couverture complète.',
               'images': records}
    (OUT / 'comparaison.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
