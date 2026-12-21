import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from smartparking.export_experiment import export
from smartparking.review_overlaps import create_review
from smartparking.review_train_days import review


def write_manifest(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['filepath','label','split']);w.writeheader();w.writerows(rows)


def test_portable_export_only_manifest_files(tmp_path):
    data=tmp_path/'project'/'data'; source=data/'processed'/'train'/'libre';source.mkdir(parents=True)
    (source/'a.jpg').write_bytes(b'image-a');(source/'other.jpg').write_bytes(b'excluded')
    write_manifest(data/'processed'/'metadata.csv',[{'filepath':'train/libre/a.jpg','label':'Libre','split':'train'},{'filepath':'train/libre/other.jpg','label':'Libre','split':'train'}])
    manifest=data/'experiment_v1'/'manifest.csv';rows=[{'filepath':'../processed/train/libre/a.jpg','label':'0','split':'train'}];write_manifest(manifest,rows)
    target=tmp_path/'package'; info=export(manifest,target,expected=1,dry_run=True)
    assert info['images']==1 and not target.exists()
    info=export(manifest,target,expected=1)
    assert (target/'data'/'processed'/'train'/'libre'/'a.jpg').read_bytes()==b'image-a'
    assert not (target/'data'/'processed'/'train'/'libre'/'other.jpg').exists()
    assert (target/'data'/'experiment_v1'/'manifest.csv').read_bytes()==manifest.read_bytes()
    with (target/'data'/'processed'/'metadata.csv').open(encoding='utf8',newline='') as f: metadata=list(csv.DictReader(f))
    assert len(metadata)==1 and metadata[0]['filepath']=='train/libre/a.jpg'
    with pytest.raises(ValueError,match='non vide'): export(manifest,target,expected=1)
    with pytest.raises(ValueError,match='chevauchant'): export(manifest,source/'nested',expected=1)


@pytest.mark.parametrize('bad',[
    {'filepath':'../../processed/train/libre/a.jpg','label':'0','split':'train'},
    {'filepath':'../processed/train/libre/a.jpg','label':'1','split':'train'},
    {'filepath':'../processed/train/libre/a.jpg','label':'0','split':'test'},
    {'filepath':'C:/outside.jpg','label':'0','split':'train'},
])
def test_export_rejects_bad_paths_or_labels(tmp_path,bad):
    data=tmp_path/'data';(data/'processed'/'train'/'libre').mkdir(parents=True)
    (data/'processed'/'train'/'libre'/'a.jpg').write_bytes(b'x');manifest=data/'experiment_v1'/'manifest.csv';write_manifest(manifest,[bad])
    with pytest.raises(ValueError):export(manifest,tmp_path/'out',expected=1)


def test_overlap_board_matches_iou_table(tmp_path):
    config={'reference':{'camera_id':'c','image':'ref.png','width':100,'height':100},'regions':[{'id':'P1','type':'rectangle','x':10,'y':10,'width':30,'height':30},{'id':'P2','type':'rectangle','x':20,'y':10,'width':30,'height':30}]}
    path=tmp_path/'config.json';path.write_text(json.dumps(config),encoding='utf8');image=tmp_path/'reference.png';cv2.imwrite(str(image),np.zeros((100,100,3),dtype=np.uint8))
    out=tmp_path/'review';create_review(path,image,out)
    with (out/'tableau_iou.csv').open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==1 and rows[0]['region_a']=='P1' and float(rows[0]['iou'])==pytest.approx(.5)
    assert cv2.imread(str(out/'planche_recouvrements.png')) is not None


def test_train_day_review_rejects_nontrain_and_records_gate_failures(tmp_path,monkeypatch):
    root=tmp_path/'dataset';(root/'train').mkdir(parents=True);ref=root/'train'/'2020-01-01_ref.png';img=np.zeros((50,50,3),dtype=np.uint8);cv2.imwrite(str(ref),img)
    files=[]
    for day in ('2020-01-02','2020-01-03'):
        p=root/'train'/f'{day}_a.png';cv2.imwrite(str(p),img);files.append(p)
    cfg=tmp_path/'config.json';cfg.write_text(json.dumps({'reference':{'camera_id':'c','image':'train/'+ref.name,'width':50,'height':50},'regions':[{'id':'P1','type':'rectangle','x':10,'y':10,'width':20,'height':20}]}),encoding='utf8')
    dates=tmp_path/'dates.json';dates.write_text(json.dumps({'2020-01-02':'train','2020-01-03':'test'}),encoding='utf8')
    with pytest.raises(ValueError,match='non Train'):review(root,cfg,dates,files,tmp_path/'out')
    dates.write_text(json.dumps({'2020-01-02':'train','2020-01-03':'train'}),encoding='utf8')
    calls=iter([{'inliers':100},ValueError('correspondances insuffisantes')])
    def fake_gate(*args):
        result=next(calls)
        if isinstance(result,Exception):raise result
        return result
    monkeypatch.setattr('smartparking.review_train_days.check_view',fake_gate)
    review(root,cfg,dates,files,tmp_path/'out')
    report=json.loads((tmp_path/'out'/'rapport_journees.json').read_text(encoding='utf8'))
    assert [x['status'] for x in report['results']]==['accepte','rejete']
    assert (tmp_path/'out'/'grille_2020-01-02.png').exists() and not (tmp_path/'out'/'grille_2020-01-03.png').exists()
    assert not list(root.rglob('*annotations*'))


def test_export_demo_frames_requires_train_and_does_not_copy_labels(tmp_path):
    from smartparking.export_demo_images import export_frames
    root=tmp_path/'dataset';(root/'train').mkdir(parents=True)
    (root/'train'/'2020-01-01_ref.jpg').write_bytes(b'frame')
    (root/'train'/'_annotations.coco.json').write_text('private-labels',encoding='utf8')
    dates=tmp_path/'dates.json';dates.write_text(json.dumps({'2020-01-01':'train'}),encoding='utf8')
    dest=tmp_path/'portable';assert export_frames(root,dates,dest,frames=('2020-01-01_ref.jpg',))==1
    assert (dest/'train'/'2020-01-01_ref.jpg').read_bytes()==b'frame'
    assert not list(dest.rglob('*.json'))
    dates.write_text(json.dumps({'2020-01-01':'test'}),encoding='utf8')
    with pytest.raises(ValueError,match='Train'): export_frames(root,dates,tmp_path/'invalid',frames=('2020-01-01_ref.jpg',))


def test_code_export_excludes_data_and_refuses_overwrite(tmp_path):
    from smartparking.export_code import export_code
    from zipfile import ZipFile
    root=tmp_path/'project'
    for directory in ('configs','smartparking','tests','docs/figures','data/processed'):(root/directory).mkdir(parents=True,exist_ok=True)
    for path in ('.gitignore','README.md','requirements.txt','pytest.ini','configs/parking_auto.json','smartparking/localization.py','tests/test_experiment.py'):
        (root/path).write_text('content',encoding='utf8')
    (root/'data/processed/private.jpg').write_bytes(b'dataset')
    output=tmp_path/'code.zip';export_code(root,output)
    with ZipFile(output) as z:
        assert 'smartparking/localization.py' in z.namelist()
        assert not any(x.startswith('data/') for x in z.namelist())
        assert z.testzip() is None
    with pytest.raises(FileExistsError):export_code(root,output)
