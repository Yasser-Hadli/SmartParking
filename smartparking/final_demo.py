"""Fixed presentation crop for the verified UFPR04 P001–P009 sector."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from smartparking import ufpr04_sectors as S, pipeline_v3 as P

DIRECTORY = S.U.ROOT / 'demo_images/final_demo'
MANIFEST = DIRECTORY / 'manifest.json'
SECTOR_ID = 'rangee_p001_p009'


def sector(config):
    return next(s for s in config['secteurs'] if s['id'] == SECTOR_ID)


def crop_bounds(config):
    ids = set(sector(config)['regions'])
    pts = np.array([point for r in config['regions'] if r['id'] in ids for point in r['points']])
    left, top = np.min(pts, axis=0)
    right, bottom = np.max(pts, axis=0)
    width, height = config['reference']['width'], config['reference']['height']
    return [max(0, int(left) - 25), max(0, int(top) - 25),
            min(width, int(right) + 26), min(height, int(bottom) + 26)]


def crop(image, bounds):
    x1, y1, x2, y2 = bounds
    return image[y1:y2, x1:x2].copy()


def load_manifest():
    return json.loads(MANIFEST.read_text(encoding='utf-8'))


def fingerprints():
    paths = [S.U.CONFIG, S.U.DIRECTORY / 'model_info.json', S.U.DIRECTORY / 'reference.jpg',
             P.CONFIG_256, P.MODELS_V3 / 'model_info.json', P.MODELS_V3 / 'svm_pipeline.joblib',
             P.MODELS_V3 / 'reference_1280.jpg', P.MODELS_V3 / 'fond_vide_1280.png']
    return {str(p.relative_to(S.U.ROOT)).replace('\\', '/'): P.sha256(p) for p in paths}
