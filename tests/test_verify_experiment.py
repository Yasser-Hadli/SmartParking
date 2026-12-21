import csv

import cv2
import numpy as np
import pytest

from smartparking.verify_experiment import verify


def fixture(tmp_path):
    image = tmp_path / 'data/processed/train/libre/crop.jpg'
    image.parent.mkdir(parents=True)
    manifest = tmp_path / 'data/experiment_v1/manifest.csv'
    manifest.parent.mkdir(parents=True)
    with manifest.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['filepath', 'label', 'split'])
        writer.writeheader()
        writer.writerow({'filepath': '../processed/train/libre/crop.jpg', 'label': '0', 'split': 'train'})
    return manifest, image


def write_image(path, shape):
    success, encoded = cv2.imencode('.jpg', np.zeros(shape, dtype=np.uint8))
    assert success
    path.write_bytes(encoded.tobytes())


def test_verify_valid_image(tmp_path):
    manifest, image = fixture(tmp_path)
    write_image(image, (96, 96, 3))
    assert verify(manifest, expected=1)['counts']['train']['0'] == 1
    with pytest.raises(ValueError, match='Nombre inattendu'):
        verify(manifest)


@pytest.mark.parametrize('bad', ['corrupt', 'dimension', 'missing'])
def test_verify_rejects_bad_images(tmp_path, bad):
    manifest, image = fixture(tmp_path)
    if bad == 'corrupt':
        image.write_bytes(b'not a jpeg')
    elif bad == 'dimension':
        write_image(image, (95, 96, 3))
    with pytest.raises(ValueError):
        verify(manifest, expected=1)
