"""Inspection and preparation of a COCO parking-space dataset."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import csv
import datetime as dt
import hashlib
import json
import logging
import math
import re
from pathlib import Path

import cv2
import numpy as np

SPLITS = ('train', 'valid', 'test')
FRACTIONS = {'train': .70, 'valid': .15, 'test': .15}
LABELS = {'space-empty': 'Libre', 'space-occupied': 'Occupée'}
FIELDS = ['filepath', 'label', 'source_image_id', 'source_filename', 'annotation_id', 'original_split', 'capture_date', 'site', 'space_id', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h', 'split']


def capture_date(filename):
    match = re.match(r'^(\d{4}-\d{2}-\d{2})_', filename)
    if not match:
        return None
    try:
        return dt.date.fromisoformat(match.group(1)).isoformat()
    except ValueError:
        return None


def clipped_bbox(bbox, width, height):
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x, y, w, h = map(float, bbox)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    x1, y1 = max(0, math.floor(x)), max(0, math.floor(y))
    x2, y2 = min(width, math.ceil(x + w)), min(height, math.ceil(y + h))
    return (x1, y1, x2, y2) if x1 < x2 and y1 < y2 else None


def assign_dates(date_counts, linked_dates=()):
    """Keep each date and any dates connected by identical files together."""
    parent = {d: d for d in date_counts}
    def find(d):
        while parent[d] != d:
            parent[d] = parent[parent[d]]
            d = parent[d]
        return d
    for group in linked_dates:
        group = list(group)
        for d in group[1:]:
            parent[find(d)] = find(group[0])
    groups = collections.defaultdict(collections.Counter)
    for date, counts in date_counts.items():
        groups[find(date)].update(counts)
    if len(groups) < 3:
        raise ValueError('Au moins trois groupes de dates indépendants sont nécessaires.')
    totals = sum(date_counts.values(), collections.Counter())
    labels = sorted(totals)
    target = {s: {k: totals[k] * FRACTIONS[s] for k in labels} for s in SPLITS}
    assigned = {s: collections.Counter() for s in SPLITS}
    choices = {}
    # Largest groups first; minimize total normalized squared deviations.
    ordered = sorted(groups, key=lambda g: (-sum(groups[g].values()), g))
    for i, group in enumerate(ordered):
        candidates = SPLITS if i >= 3 else (SPLITS[i],)
        def score(s):
            return sum(((assigned[t][k] + (groups[group][k] if t == s else 0) - target[t][k]) / max(target[t][k], 1)) ** 2 for t in SPLITS for k in labels)
        chosen = min(candidates, key=score)
        assigned[chosen].update(groups[group]); choices[group] = chosen
    result = {date: choices[find(date)] for date in date_counts}
    if any(assigned[s][k] == 0 for s in SPLITS for k in labels):
        raise ValueError('Impossible de garantir les deux classes dans chaque split avec ce découpage.')
    return result


def load_dataset(root):
    data = {}
    for split in SPLITS:
        path = root / split / '_annotations.coco.json'
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding='utf-8') as f:
            coco = json.load(f)
        categories = {c['id']: c['name'] for c in coco['categories']}
        mapping = {i: LABELS[name] for i, name in categories.items() if name in LABELS}
        if set(mapping.values()) != set(LABELS.values()):
            raise ValueError(f'Catégories attendues absentes de {path}: {categories}')
        images = {im['id']: im for im in coco['images']}
        if len(images) != len(coco['images']):
            raise ValueError(f'image_id dupliqué dans {path}')
        anns = collections.defaultdict(list)
        annotation_ids = [ann['id'] for ann in coco['annotations']]
        if len(annotation_ids) != len(set(annotation_ids)):
            raise ValueError(f"annotation id dupliqu? dans {path}")
        for ann in coco['annotations']:
            if ann['image_id'] not in images:
                raise ValueError(f"image_id inconnu: {split}/{ann['image_id']}")
            if ann['category_id'] not in mapping:
                raise ValueError(f"Catégorie annotée non reconnue: {split}/{ann['category_id']}")
            anns[ann['image_id']].append(ann)
        data[split] = (coco, images, anns, mapping)
    return data


def inspect(root, data):
    report = {'dataset': str(root.resolve()), 'splits': {}, 'notes': ['date_captured COCO est une date d’export apparente ; dates extraites des noms de fichiers.', 'Site/caméra et identifiant physique de place non identifiés dans les champs inspectés.']}
    dates = collections.defaultdict(set); hashes = collections.defaultdict(list); timestamps = collections.defaultdict(list)
    for split, (coco, images, anns, mapping) in data.items():
        disk = {p.name for p in (root / split).iterdir() if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg')}
        names = [im['file_name'] for im in images.values()]
        counts = collections.Counter(a['category_id'] for a in coco['annotations'])
        image_counts = collections.Counter()
        for im_id, im in images.items():
            for category in {a['category_id'] for a in anns[im_id]}: image_counts[category] += 1
            date = capture_date(im['file_name'])
            if date is None: raise ValueError(f"Date absente ou invalide: {split}/{im['file_name']}")
            dates[date].add(split)
            timestamps[im['file_name'].split('_jpg.rf.')[0]].append([split, im['file_name']])
            p = root / split / im['file_name']
            if p.is_file():
                with p.open('rb') as f: digest = hashlib.file_digest(f, 'sha256').hexdigest()
                hashes[digest].append([split, im['file_name'], date])
        report['splits'][split] = {'json': str((root / split / '_annotations.coco.json').resolve()), 'schema_keys': list(coco), 'image_fields': sorted({k for im in images.values() for k in im}), 'annotation_fields': sorted({k for a in coco['annotations'] for k in a}), 'categories': coco['categories'], 'images': len(images), 'annotations': len(coco['annotations']), 'annotations_par_categorie': {str(c['id']): counts[c['id']] for c in coco['categories']}, 'images_par_categorie': {str(c['id']): image_counts[c['id']] for c in coco['categories']}, 'fichiers_manquants': sorted(set(names)-disk), 'jpg_sans_entree': sorted(disk-set(names)), 'noms_coco_dupliques': len(names)-len(set(names)), 'dates': sorted({capture_date(im['file_name']) for im in images.values()})}
    duplicate_groups = [v for v in hashes.values() if len(v)>1]
    report['dates_total'] = len(dates); report['date_min'] = min(dates); report['date_max'] = max(dates)
    report['dates_partagees_entre_splits_origine'] = {d: sorted(s) for d,s in dates.items() if len(s)>1}
    report['doublons_sha256_groupes'] = duplicate_groups
    report['doublons_sha256_groupes_inter_splits'] = sum(len({x[0] for x in v}) > 1 for v in duplicate_groups)
    report['horodatages_identiques_groupes'] = sum(len(v)>1 for v in timestamps.values())
    report['horodatages_identiques_groupes_inter_splits'] = sum(len({x[0] for x in v})>1 for v in timestamps.values())
    return report, duplicate_groups


def prepare(root, output):
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=output/'preprocessing.log', encoding='utf-8', level=logging.WARNING, filemode='w')
    data = load_dataset(root); report, duplicates = inspect(root, data)
    (output/'inspection.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    for s, info in report['splits'].items():
        if info['fichiers_manquants'] or info['noms_coco_dupliques']:
            raise ValueError(f'Correspondance images incorrecte pour {s}; voir inspection.json')
    date_counts = collections.defaultdict(collections.Counter)
    for s, (_, images, anns, mapping) in data.items():
        for i, im in images.items():
            date_counts[capture_date(im['file_name'])].update(mapping[a['category_id']] for a in anns[i])
    date_split = assign_dates(date_counts, [{x[2] for x in group} for group in duplicates])
    (output/'date_splits.json').write_text(json.dumps(date_split, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
    counts = collections.Counter(); invalid = 0; samples = {}; drawn = False
    for split in SPLITS:
        for folder in ('libre', 'occupee'):
            (output/split/folder).mkdir(parents=True, exist_ok=True)

    def process_image(item):
        original, image_id, im, annotations, mapping = item
        img = cv2.imread(str(root/original/im['file_name']), cv2.IMREAD_COLOR)
        if img is None: raise ValueError(f"Image illisible : {original}/{im['file_name']}")
        height, width = img.shape[:2]; date = capture_date(im['file_name']); split = date_split[date]
        rows = []; examples = {}; bad = 0
        overlay = img.copy() if original == 'train' and image_id == next(iter(data['train'][1])) else None
        for ann in annotations:
            box = clipped_bbox(ann.get('bbox'), width, height)
            if box is None:
                bad += 1; logging.warning('bbox invalide: %s image=%s annotation=%s bbox=%s', original, image_id, ann.get('id'), ann.get('bbox')); continue
            x1,y1,x2,y2 = box; label = mapping[ann['category_id']]
            crop = cv2.resize(img[y1:y2,x1:x2], (96,96), interpolation=cv2.INTER_AREA if x2-x1>96 or y2-y1>96 else cv2.INTER_LINEAR)
            rel = Path(split)/('libre' if label == 'Libre' else 'occupee')/f'{original}_{image_id}_{ann["id"]}.jpg'
            if not cv2.imwrite(str(output/rel), crop, [cv2.IMWRITE_JPEG_QUALITY, 90]): raise OSError(f'Ecriture impossible: {output/rel}')
            b = ann['bbox']; rows.append(dict(filepath=rel.as_posix(), label=label, source_image_id=image_id, source_filename=im['file_name'], annotation_id=ann['id'], original_split=original, capture_date=date, site='NA', space_id='NA', bbox_x=b[0], bbox_y=b[1], bbox_w=b[2], bbox_h=b[3], split=split))
            if len(examples.get(label, [])) < 12: examples.setdefault(label, []).append(crop)
            if overlay is not None:
                color = (0,190,0) if label == 'Libre' else (0,0,230)
                cv2.rectangle(overlay,(x1,y1),(x2,y2),color,1); cv2.putText(overlay,'Libre' if label=='Libre' else 'Occupee',(x1,max(10,y1-2)),cv2.FONT_HERSHEY_SIMPLEX,.3,color,1,cv2.LINE_AA)
        return rows, examples, bad, overlay

    cv2.setNumThreads(1)
    items = ((original, image_id, im, annotations[image_id], mapping)
             for original, (_, images, annotations, mapping) in data.items()
             for image_id, im in images.items())
    # Bound outstanding work so completed crops cannot accumulate in memory.
    with (output/'metadata.csv').open('w', newline='', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=8) as executor:
        writer = csv.DictWriter(f, fieldnames=FIELDS); writer.writeheader()
        pending = collections.deque()
        def consume(future):
            nonlocal invalid, drawn
            rows, examples, bad, overlay = future.result()
            writer.writerows(rows); invalid += bad
            for row in rows: counts[(row['split'], row['label'])] += 1
            for label, crops in examples.items():
                samples.setdefault(label, []).extend(crops[:max(0, 12-len(samples.get(label, [])))])
            if overlay is not None:
                cv2.imwrite(str(output/'annotations_verite_terrain.jpg'), overlay); drawn = True
        for n, item in enumerate(items, 1):
            pending.append(executor.submit(process_image, item))
            if len(pending) >= 32: consume(pending.popleft())
            if n % 500 == 0: print(f'{n} images planifi?es', flush=True)
        while pending: consume(pending.popleft())
    for label, crops in samples.items():
        rows = [np.hstack(crops[i:i+4]) for i in range(0,len(crops)-3,4)]
        if rows: cv2.imwrite(str(output/('exemples_libre.jpg' if label == 'Libre' else 'exemples_occupee.jpg')),np.vstack(rows))
    summary = {'vignettes': sum(counts.values()), 'par_split_et_classe': {s: {label: counts[(s,label)] for label in LABELS.values()} for s in SPLITS}, 'bboxes_invalides': invalid, 'dates_par_split': {s: sorted(d for d,v in date_split.items() if v==s) for s in SPLITS}}
    if any(not counts[(s,label)] for s in SPLITS for label in LABELS.values()): raise ValueError('Une classe est absente après extraction.')
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',type=Path,required=True); p.add_argument('--output',type=Path,default=Path('data/processed')); args=p.parse_args()
    root=args.dataset.resolve(); output=args.output.resolve()
    if output == root or root in output.parents or output in root.parents: raise ValueError('La sortie doit être séparée du dataset original.')
    if output.exists() and any(output.iterdir()): raise ValueError(f'La sortie doit être vide : {output}')
    prepare(root,output)

if __name__ == '__main__': main()

