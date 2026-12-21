"""Create a balanced manifest and audit sampled processed crops, without changing them."""
import argparse
import collections
import csv
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from smartparking.prepare import capture_date, clipped_bbox

SPLITS = ('train', 'valid', 'test')
LABELS = {'Libre': 0, 'Occupée': 1}
SEED = 20261220
QUOTAS = {'train': 6000, 'valid': 1500, 'test': 1500}
MANIFEST_FIELDS = ['filepath', 'label', 'split', 'capture_date', 'original_split', 'source_image_id', 'source_filename', 'annotation_id', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h']


def select_balanced(df, quotas=QUOTAS, seed=SEED):
    """Round-robin dates, then source images; per-image crops are shuffled.

    Each class is selected separately. One crop per source is selected before
    a source can supply another crop within its date and class.
    """
    rng = random.Random(seed)
    chosen = []
    for split in SPLITS:
        for label in LABELS:
            group = df[(df['split'] == split) & (df['label'] == label)]
            if len(group) < quotas[split]:
                raise ValueError(f'Not enough examples: {split}/{label}')
            date_queues = {}
            for date, day in group.groupby('capture_date', sort=True):
                source_queues = []
                for _, source in day.groupby(['original_split', 'source_image_id'], sort=True):
                    indices = list(source.index)
                    rng.shuffle(indices)
                    source_queues.append(collections.deque(indices))
                rng.shuffle(source_queues)
                date_queues[date] = collections.deque(source_queues)
            dates = list(date_queues)
            rng.shuffle(dates)
            active_dates = collections.deque(dates)
            for _ in range(quotas[split]):
                if not active_dates: raise ValueError('Insufficient unique rows')
                date = active_dates.popleft()
                sources = date_queues[date]
                source = sources.popleft()
                chosen.append(source.popleft())
                if source: sources.append(source)
                if sources: active_dates.append(date)
    result = df.loc[chosen].copy()
    if len(result.index.unique()) != len(result): raise ValueError('Duplicate selected rows')
    return result


def validate_metadata(df):
    required = {'filepath', 'label', 'split', 'capture_date', 'original_split', 'source_image_id', 'source_filename', 'annotation_id', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h'}
    if not required.issubset(df.columns): raise ValueError('Missing metadata columns')
    if set(df['split']) != set(SPLITS) or set(df['label']) != set(LABELS): raise ValueError('Unexpected splits or labels')
    if (df['capture_date'] == '').any(): raise ValueError('Missing capture date')
    if df['filepath'].duplicated().any(): raise ValueError('Duplicate path in metadata')
    if (df.groupby('capture_date')['split'].nunique() > 1).any(): raise ValueError('Date leakage')
    if (df.groupby(['original_split', 'source_image_id'])['split'].nunique() > 1).any(): raise ValueError('Source leakage')
    for split in SPLITS:
        if set(df.loc[df['split'] == split, 'label']) != set(LABELS): raise ValueError('Missing class')


def resolve_crop(processed, relative):
    p = Path(relative)
    if p.is_absolute(): raise ValueError('Absolute source path')
    root = processed.resolve()
    target = (root/p).resolve()
    if root not in target.parents: raise ValueError('Path escapes processed root')
    return target


def write_manifest(selected, processed, output):
    rows = []
    for row in selected.to_dict('records'):
        path = resolve_crop(processed, row['filepath'])
        if not path.is_file(): raise FileNotFoundError(path)
        # relative to the manifest directory, portable when both directories move together
        import os
        row['filepath'] = Path(os.path.relpath(path, output)).as_posix()
        row['label'] = LABELS[row['label']]
        rows.append({k: row[k] for k in MANIFEST_FIELDS})
    with (output/'manifest.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS); w.writeheader(); w.writerows(rows)
    return rows


def phash(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32,32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8,:8].flatten()[1:]
    bits = low > np.median(low)
    return sum(int(bit) << i for i, bit in enumerate(bits))


def audit(selected, dataset, processed, output):
    sample = select_balanced(selected, {s: 50 for s in SPLITS}, seed=SEED+1)
    # Keep COCO verification independent of the processed metadata label and bbox.
    lookup = {}
    for original in SPLITS:
        wanted = sample[sample['original_split'] == original]
        with (dataset/original/'_annotations.coco.json').open(encoding='utf-8') as f: coco = json.load(f)
        imgs = {str(i['id']): i for i in coco['images']}
        wanted_ids = set(wanted['annotation_id'])
        anns = {str(a['id']): a for a in coco['annotations'] if str(a['id']) in wanted_ids}
        cats = {c['id']: c['name'] for c in coco['categories']}
        for row in wanted.to_dict('records'):
            im = imgs.get(row['source_image_id']); ann = anns.get(row['annotation_id'])
            lookup[(original,row['annotation_id'])] = (im, ann, cats)
        del coco, imgs, anns, cats
    report_rows = []; tiles = collections.defaultdict(list); sources = {}; errors = []
    cat_labels = {'space-empty': 'Libre', 'space-occupied': 'Occupée'}
    for row in sample.to_dict('records'):
        key = (row['original_split'], row['annotation_id'])
        im, ann, cats = lookup[key]
        problems = []
        if im is None or ann is None: problems.append('COCO entry missing')
        else:
            if str(ann['image_id']) != row['source_image_id'] or im['file_name'] != row['source_filename']: problems.append('source mismatch')
            if cat_labels.get(cats.get(ann['category_id'])) != row['label']: problems.append('label mismatch')
            box = [float(row['bbox_'+x]) for x in ('x','y','w','h')]
            if box != list(map(float,ann['bbox'])): problems.append('bbox mismatch')
            if capture_date(im['file_name']) != row['capture_date']: problems.append('date mismatch')
        source_path = dataset/row['original_split']/row['source_filename']
        source = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        crop = cv2.imread(str(resolve_crop(processed, row['filepath'])), cv2.IMREAD_COLOR)
        if source is None: problems.append('unreadable source')
        if crop is None or crop.shape != (96,96,3): problems.append('unreadable crop or incorrect dimensions')
        if source is not None and crop is not None and ann is not None:
            h,w = source.shape[:2]; b = clipped_bbox(ann['bbox'],w,h)
            if not b: problems.append('invalid bbox')
            else:
                x1,y1,x2,y2=b
                resized=cv2.resize(source[y1:y2,x1:x2], (96,96), interpolation=cv2.INTER_AREA if x2-x1>96 or y2-y1>96 else cv2.INTER_LINEAR)
                ok, encoded=cv2.imencode('.jpg',resized,[cv2.IMWRITE_JPEG_QUALITY,90])
                reconstructed=cv2.imdecode(encoded,cv2.IMREAD_COLOR) if ok else None
                if reconstructed is None or not np.array_equal(reconstructed,crop): problems.append('crop pixel mismatch')
            source_key=(row['original_split'],row['source_image_id'])
            if source_key not in sources: sources[source_key] = {'split': row['split'], 'date': row['capture_date'], 'source_filename': row['source_filename'], 'original_split': row['original_split'], 'source_image_id': row['source_image_id'], 'hash': phash(source)}
        if crop is not None:
            tile=np.full((132,180,3),255,dtype=np.uint8); tile[:96,:96]=crop
            cv2.putText(tile,row['label'].replace('Occupée','Occupee'),(100,18),cv2.FONT_HERSHEY_SIMPLEX,.36,(0,0,0),1,cv2.LINE_AA)
            cv2.putText(tile,row['capture_date'],(99,38),cv2.FONT_HERSHEY_SIMPLEX,.31,(0,0,0),1,cv2.LINE_AA)
            cv2.putText(tile,row['original_split']+'/'+row['source_image_id'],(99,58),cv2.FONT_HERSHEY_SIMPLEX,.31,(0,0,0),1,cv2.LINE_AA)
            cv2.putText(tile,'ann '+row['annotation_id'],(99,78),cv2.FONT_HERSHEY_SIMPLEX,.31,(0,0,0),1,cv2.LINE_AA)
            tiles[(row['split'],row['label'])].append(tile)
        status='; '.join(problems) if problems else 'OK'
        if problems: errors.append({'filepath':row['filepath'],'issues':problems})
        report_rows.append({**{k:row[k] for k in MANIFEST_FIELDS if k != 'label'},'label':LABELS[row['label']],'status':status})
    with (output/'audit_echantillon.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(report_rows[0]));w.writeheader();w.writerows(report_rows)
    for (split,label), images in tiles.items():
        for start in range(0,len(images),25):
            batch=images[start:start+25]; blank=np.full((132,180,3),255,dtype=np.uint8)
            batch += [blank]*(25-len(batch))
            sheet=np.vstack([np.hstack(batch[i:i+5]) for i in range(0,25,5)])
            cv2.imwrite(str(output/f'planche_{split}_{LABELS[label]}_{start//25+1}.jpg'),sheet)
    vals=list(sources.values()); pairs=[]; totals=collections.Counter(); closest={}
    for i,a in enumerate(vals):
        for b in vals[i+1:]:
            if a['split']==b['split']: continue
            k=tuple(sorted((a['split'],b['split']))); dist=(a['hash']^b['hash']).bit_count(); totals[k]+=1
            closest[k]=min(closest.get(k,63),dist)
            if dist<=8: pairs.append((dist,a,b))
    pairs.sort(key=lambda x:(x[0],x[1]['source_filename'],x[2]['source_filename']))
    with (output/'similarites_sources_phash.csv').open('w',encoding='utf-8',newline='') as f:
        fields=['distance','split_a','date_a','original_split_a','source_image_id_a','source_filename_a','split_b','date_b','original_split_b','source_image_id_b','source_filename_b']
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for distance,a,b in pairs:
            item={'distance':distance}
            for suffix,obj in (('a',a),('b',b)):
                for k in ('split','date','original_split','source_image_id','source_filename'): item[k+'_'+suffix]=obj[k]
            w.writerow(item)
    # Small visual review set: a low pHash distance is a similarity signal, not proof of duplication.
    for i, (distance, a, b) in enumerate(pairs[:8], 1):
        images = []
        for obj in (a, b):
            image = cv2.imread(str(dataset/obj['original_split']/obj['source_filename']))
            if image is None: raise ValueError('Unreadable source during similarity visualization')
            image = cv2.resize(image, (320, 320))
            cv2.putText(image, obj['split']+' '+obj['date'], (5,16), cv2.FONT_HERSHEY_SIMPLEX, .4, (0,255,255), 1)
            images.append(image)
        sheet = np.hstack(images)
        cv2.putText(sheet, 'distance '+str(distance), (5,315), cv2.FONT_HERSHEY_SIMPLEX, .45, (0,255,255), 1)
        if not cv2.imwrite(str(output/f'similarite_phash_{i:02}.jpg'), sheet): raise OSError('Could not write similarity visualization')
    return {'seed':SEED+1,'sample_counts': {s:{str(LABELS[l]):int(((sample['split']==s)&(sample['label']==l)).sum()) for l in LABELS} for s in SPLITS}, 'sample_size':len(sample), 'errors':errors, 'source_images_phash':len(vals), 'phash_cross_split_comparisons':{ '/'.join(k):v for k,v in totals.items()}, 'phash_min_distance':{'/'.join(k):v for k,v in closest.items()}, 'phash_pairs_distance_le_8':len(pairs), 'phash_bits':63, 'phash_threshold':8}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--processed',type=Path,default=Path('data/processed')); p.add_argument('--dataset',type=Path,required=True); p.add_argument('--output',type=Path,default=Path('data/experiment_v1')); args=p.parse_args()
    processed=args.processed.resolve(); dataset=args.dataset.resolve(); output=args.output.resolve()
    if output == processed or processed in output.parents or output in processed.parents or output == dataset or dataset in output.parents or output in dataset.parents: raise ValueError('Output must be separate from processed and original dataset')
    if output.exists() and any(output.iterdir()): raise ValueError(f'Output must be empty: {output}')
    output.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(processed/'metadata.csv',dtype=str,keep_default_na=False)
    validate_metadata(df)
    selected=select_balanced(df); del df
    manifest=write_manifest(selected,processed,output)
    audit_report=audit(selected,dataset,processed,output)
    summary={'seed':SEED,'selected':len(manifest),'counts':{},'audit':audit_report}
    for s in SPLITS:
        part=selected[selected['split']==s]
        summary['counts'][s]={'labels':{str(LABELS[l]):int((part['label']==l).sum()) for l in LABELS},'dates':int(part['capture_date'].nunique()),'source_images':int(part[['original_split','source_image_id']].drop_duplicates().shape[0]),'max_crops_per_source':int(part.groupby(['original_split','source_image_id']).size().max()),'max_crops_per_date':int(part.groupby('capture_date').size().max())}
    (output/'rapport.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    if audit_report['errors']: raise ValueError('Audit errors: see rapport.json')

if __name__=='__main__': main()
