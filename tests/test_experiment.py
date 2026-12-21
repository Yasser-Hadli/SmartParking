import collections
import csv
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from smartparking.experiment import LABELS, QUOTAS, SPLITS, resolve_crop, select_balanced, validate_metadata


def fake_metadata():
    rows=[]
    for split in SPLITS:
        for label in LABELS:
            for day in range(3):
                for source in range(4):
                    for ann in range(3):
                        image_id=f'{split}-{day}-{source}'
                        rows.append({'filepath':f'{split}/{label}/{day}-{source}-{ann}.jpg', 'label':label, 'split':split, 'capture_date':f'{split}-{day}', 'original_split':'train', 'source_image_id':image_id, 'source_filename':image_id+'.jpg', 'annotation_id':str(ann), 'bbox_x':'0', 'bbox_y':'0', 'bbox_w':'10', 'bbox_h':'10'})
    return pd.DataFrame(rows)


def test_selection_reproducible_diverse_and_balanced():
    df=fake_metadata(); quotas={s:9 for s in SPLITS}
    first=select_balanced(df,quotas,42); second=select_balanced(df,quotas,42)
    assert first.index.tolist()==second.index.tolist()
    assert first.index.is_unique
    for split in SPLITS:
        for label in LABELS:
            x=first[(first['split']==split)&(first['label']==label)]
            assert len(x)==9 and x['capture_date'].nunique()==3
            assert x.groupby('source_image_id').size().max()==1
    with pytest.raises(ValueError): select_balanced(df,{s:1000 for s in SPLITS},42)


def test_validate_rejects_date_and_source_leaks():
    df=fake_metadata(); validate_metadata(df)
    leak=df.copy(); leak.loc[leak['split']=='valid','capture_date']='train-0'
    with pytest.raises(ValueError,match='Date leakage'): validate_metadata(leak)
    leak=df.copy(); leak.loc[leak['split']=='valid','source_image_id']='train-0-0'
    with pytest.raises(ValueError,match='Source leakage'): validate_metadata(leak)


def test_path_resolver_rejects_escape(tmp_path):
    root=tmp_path/'processed'; root.mkdir()
    assert resolve_crop(root,'train/a.jpg')==root/'train'/'a.jpg'
    with pytest.raises(ValueError): resolve_crop(root,'../outside.jpg')
    with pytest.raises(ValueError): resolve_crop(root,str((tmp_path/'outside.jpg').resolve()))


def validate_manifest(path, expected_counts):
    root=path.parent.parent/'processed'; seen=set(); dates=collections.defaultdict(set); sources=collections.defaultdict(set); counts=collections.Counter()
    with path.open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        assert row['split'] in SPLITS and row['label'] in ('0','1')
        path_obj=(path.parent/row['filepath']).resolve()
        assert root.resolve() in path_obj.parents and path_obj.is_file()
        assert path_obj not in seen; seen.add(path_obj)
        image=cv2.imdecode(np.frombuffer(path_obj.read_bytes(),dtype=np.uint8),cv2.IMREAD_COLOR)
        assert image is not None and image.shape==(96,96,3)
        counts[row['split'],row['label']]+=1
        dates[row['capture_date']].add(row['split'])
        sources[(row['original_split'],row['source_image_id'])].add(row['split'])
    assert all(len(v)==1 for v in dates.values())
    assert all(len(v)==1 for v in sources.values())
    assert counts==expected_counts


def test_manifest_validation_on_fixture(tmp_path):
    root=tmp_path/'processed'; folder=root/'train'; folder.mkdir(parents=True)
    path=folder/'crop.jpg'; assert cv2.imwrite(str(path),__import__('numpy').zeros((96,96,3),dtype='uint8'))
    out=tmp_path/'experiment'; out.mkdir(); manifest=out/'manifest.csv'
    fields=['filepath','label','split','capture_date','original_split','source_image_id']
    with manifest.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerow(dict(filepath='../processed/train/crop.jpg',label='0',split='train',capture_date='2020-01-01',original_split='train',source_image_id='0'))
    validate_manifest(manifest,collections.Counter({('train','0'):1}))
    cv2.imwrite(str(path),__import__('numpy').zeros((12,12,3),dtype='uint8'))
    with pytest.raises(AssertionError): validate_manifest(manifest,collections.Counter({('train','0'):1}))


def test_real_experiment_manifest_if_present():
    path=Path('data/experiment_v1/manifest.csv')
    if not path.exists(): pytest.skip('Experimental manifest not present')
    validate_manifest(path,collections.Counter({(s,str(label)):QUOTAS[s] for s in SPLITS for label in (0,1)}))


def test_real_manifest_matches_processed_metadata():
    path=Path('data/experiment_v1/manifest.csv')
    if not path.exists(): pytest.skip('Experimental manifest not present')
    manifest=pd.read_csv(path,dtype=str,keep_default_na=False)
    metadata_path=Path('data/processed/metadata.csv')
    if not metadata_path.is_file():
        metadata_path=Path('data/experiment_v1/metadata_subset.csv')
    metadata=pd.read_csv(metadata_path,dtype=str,keep_default_na=False)
    manifest['filepath']=manifest['filepath'].str.removeprefix('../processed/')
    joined=manifest.merge(metadata,on='filepath',how='left',suffixes=('_experiment','_source'),validate='one_to_one',indicator=True)
    assert (joined['_merge']=='both').all()
    assert (joined['split_experiment']==joined['split_source']).all()
    assert (joined['label_experiment']==joined['label_source'].map({k:str(v) for k,v in LABELS.items()})).all()
    for field in ('capture_date','original_split','source_image_id','source_filename','annotation_id','bbox_x','bbox_y','bbox_w','bbox_h'):
        assert (joined[field+'_experiment']==joined[field+'_source']).all()
