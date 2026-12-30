import copy
import json

import numpy as np
import pytest

from smartparking import dataset_v3 as D, pipeline_ufpr04 as U, ufpr04_sectors as S


def test_experimental_config_preserves_original_and_validates_geometry(tmp_path):
    config = S.load_config()
    original = json.loads(U.CONFIG.read_text(encoding='utf-8'))
    assert config['regions'] == original['regions']
    assert not config['couverture_complete']
    altered = copy.deepcopy(config)
    altered['regions'][0]['points'][0][0] += 1
    path = tmp_path / 'altered.json'
    path.write_text(json.dumps(altered), encoding='utf-8')
    with pytest.raises(ValueError):
        S.load_config(path)


def test_scope_preserves_predictions_and_rejection():
    cfg = S.load_config()
    model = U.load_model()
    image = D.read_bgr(U.ROOT / 'demo_images/ufpr04/2012-12-08_07_30_02.jpg')
    full = U.analyse(image, model)
    assert full.statut == 'analysee'
    scoped = S.scope(full, cfg, cfg['secteurs'][0]['nom'])
    assert len(full.places) == 28 and len(scoped.places) == 9
    assert [(p.id, p.etat, p.score) for p in scoped.places] == [(p.id, p.etat, p.score) for p in full.places[:9]]
    assert S.render(scoped, cfg['secteurs'][0]['nom']).shape == full.image.shape
    rejected = U.analyse(np.zeros((720, 1280, 3), dtype=np.uint8), model)
    assert rejected.statut == 'rejetee'
    assert not S.scope(rejected, cfg, cfg['secteurs'][0]['nom']).places
