import hashlib

from smartparking import dataset_v3 as D, final_demo as F, pipeline_ufpr04 as U, ufpr04_sectors as S


def test_manifest_selected_cases_and_crop():
    m = F.load_manifest()
    cfg = S.load_config()
    assert m['crop_xyxy'] == F.crop_bounds(cfg)
    assert m['empreintes_ressources'] == F.fingerprints()
    assert m['places'] == F.sector(cfg)['regions']
    assert m['nb_selectionnes'] == len(m['images']) <= 10
    assert m['nb_selectionnes'] > 0
    for row in m['images']:
        path = F.DIRECTORY / row['fichier']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
        assert row['statut'] == 'analysee'
        assert row['secteur_integralement_correct']
        assert all(row['secteur_annotations'][p] == row['secteur_predictions'][p] for p in m['places'])
    x1, y1, x2, y2 = m['crop_xyxy']
    for region in cfg['regions']:
        if region['id'] in m['places']:
            assert all(x1 <= x < x2 and y1 <= y < y2 for x, y in region['points'])


def test_gallery_image_is_reanalysed_without_annotation_input():
    m = F.load_manifest()
    row = m['images'][0]
    model = U.load_model()
    result = U.analyse(D.read_bgr(F.DIRECTORY / row['fichier']), model)
    assert result.statut == 'analysee'
    scoped = S.scope(result, S.load_config(), m['secteur'])
    assert {p.id:p.etat for p in scoped.places} == row['secteur_predictions']
