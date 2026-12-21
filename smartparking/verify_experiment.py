"""Verify every experimental crop without accessing the original PKLot dataset."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from smartparking.export_experiment import inspect_manifest


def verify(manifest: Path, expected: int = 18000):
    _, _, records, counts, total_bytes = inspect_manifest(manifest, expected=expected)
    if expected == 18000:
        for split, quota in (('train', 6000), ('valid', 1500), ('test', 1500)):
            for label in ('0', '1'):
                if counts[(split, label)] != quota:
                    raise ValueError(f'Repartition incorrecte : {split}, {label}')
    for source, _ in records:
        try:
            image = cv2.imdecode(np.frombuffer(source.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        except (OSError, cv2.error) as exc:
            raise ValueError(f'Image illisible : {source}') from exc
        if image is None or image.shape != (96, 96, 3):
            raise ValueError(f'Image illisible ou dimensions incorrectes : {source}')
    return {'images': len(records), 'bytes': total_bytes,
            'counts': {s: {l: counts[(s, l)] for l in ('0', '1')}
                       for s in ('train', 'valid', 'test')}}


def main():
    parser = argparse.ArgumentParser(description='Verifier toutes les images du manifeste experimental.')
    parser.add_argument('--manifest', type=Path, default=Path('data/experiment_v1/manifest.csv'))
    args = parser.parse_args()
    print(json.dumps(verify(args.manifest), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
