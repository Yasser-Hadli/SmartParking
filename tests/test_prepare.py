import collections
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from smartparking.prepare import assign_dates, capture_date, clipped_bbox, prepare


def test_dates_and_boxes():
    assert capture_date('2013-04-10_12_00_06_jpg.rf.x.jpg') == '2013-04-10'
    assert capture_date('2013-02-30_12.jpg') is None
    assert capture_date('unknown.jpg') is None
    assert clipped_bbox([-2, 1.5, 5, 3], 10, 10) == (0, 1, 3, 5)
    assert clipped_bbox([11, 0, 1, 1], 10, 10) is None
    assert clipped_bbox([0, 0, -1, 1], 10, 10) is None
    assert clipped_bbox([float('nan'), 0, 1, 1], 10, 10) is None


def test_date_split_preserves_groups_and_classes():
    counts = {f'2020-01-{i:02}': collections.Counter({'Libre': 10, 'Occupée': 10}) for i in range(1, 11)}
    result = assign_dates(counts, [{'2020-01-01', '2020-01-02'}])
    assert result['2020-01-01'] == result['2020-01-02']
    assert set(result.values()) == {'train', 'valid', 'test'}
    assert result == assign_dates(counts, [{'2020-01-01', '2020-01-02'}])
    with pytest.raises(ValueError):
        assign_dates({'2020-01-01': counts['2020-01-01']})


def test_end_to_end(tmp_path):
    root = tmp_path/'source'; output = tmp_path/'out'
    categories = [{'id': 0, 'name': 'spaces'}, {'id': 4, 'name': 'space-empty'}, {'id': 8, 'name': 'space-occupied'}]
    for i, split in enumerate(('train', 'valid', 'test'), 1):
        folder = root/split; folder.mkdir(parents=True)
        name = f'2020-01-0{i}_12_00_00_jpg.rf.x.jpg'
        # Distinct encoded images avoid linking all dates through exact duplicates.
        cv2.imwrite(str(folder/name), np.full((30, 30, 3), i*30, dtype=np.uint8))
        coco = {'categories': categories, 'images': [{'id': 0, 'file_name': name}], 'annotations': [
            {'id': 0, 'image_id': 0, 'category_id': 4, 'bbox': [-2, 0, 12, 12]},
            {'id': 1, 'image_id': 0, 'category_id': 8, 'bbox': [10, 10, 12, 12]},
            {'id': 2, 'image_id': 0, 'category_id': 4, 'bbox': [0, 0, -1, 1]}]}
        (folder/'_annotations.coco.json').write_text(json.dumps(coco), encoding='utf-8')
    prepare(root, output)
    with (output/'metadata.csv').open(encoding='utf-8', newline='') as f: rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert {row['label'] for row in rows} == {'Libre', 'Occupée'}
    assert all(row['site'] == row['space_id'] == 'NA' for row in rows)
    assert all(cv2.imread(str(output/row['filepath'])).shape[:2] == (96,96) for row in rows)
    assert all({row['label'] for row in rows if row['split']==s} == {'Libre', 'Occupée'} for s in ('train','valid','test'))
    assert json.loads((output/'summary.json').read_text(encoding='utf-8'))['bboxes_invalides'] == 3
