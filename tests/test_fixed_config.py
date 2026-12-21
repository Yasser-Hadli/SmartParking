import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from smartparking.build_fixed_config import REFERENCE, build_document, clip_bbox, generate
from smartparking.demo_fixed import check_view, run
from smartparking.localization import parse_config
from smartparking.region_quality import summarize


def fake_coco():
    return {'images':[{'id':7,'file_name':REFERENCE,'width':320,'height':320}],
            'categories':[{'id':0,'name':'spaces','supercategory':'none'}, {'id':1,'name':'space-empty','supercategory':'spaces'}, {'id':2,'name':'space-occupied','supercategory':'spaces'}],
            'annotations':[{'id':22,'image_id':7,'category_id':1,'bbox':[40,11,20,22]}, {'id':20,'image_id':7,'category_id':2,'bbox':[10.2,10,20,22]}, {'id':23,'image_id':8,'category_id':2,'bbox':[2,2,20,20]}]}


def test_stable_order_independent_of_occupancy_and_input_order():
    data=fake_coco(); first,report=build_document(data,REFERENCE,(320,320,3),'train')
    data['annotations'].reverse()
    for ann in data['annotations']:
        if ann['image_id']==7: ann['category_id']=3-ann['category_id']
    second,_=build_document(data,REFERENCE,(320,320,3),'train')
    assert first==second and [r['id'] for r in first['regions']]==['P001','P002']
    assert first['regions'][0]['x']==10 and report['source_annotations']==2
    with pytest.raises(ValueError,match='Train'): build_document(data,REFERENCE,(320,320,3),'test')
    next(a for a in data['annotations'] if a['image_id']==7)['category_id']=99
    with pytest.raises(ValueError,match='hors hierarchie'): build_document(data,REFERENCE,(320,320,3),'train')


def test_invalid_clipping_and_diagnostic():
    assert clip_bbox([-1.2,1.5,5,4],20,20)==(0,1,4,6)
    assert clip_bbox([0,0,-1,1],20,20) is None
    assert clip_bbox([0,0,float('nan'),1],20,20) is None
    data=fake_coco(); data['annotations'].append({'id':99,'image_id':7,'category_id':1,'bbox':[0,0,-1,3]})
    data['annotations'].append({'id':100,'image_id':7,'category_id':2,'bbox':[-2,1,20,22]})
    data['annotations'].append({'id':101,'image_id':7,'category_id':1,'bbox':[-2,1,20,22]})
    doc,report=build_document(data,REFERENCE,(320,320,3),'train')
    assert len(report['invalid_boxes'])==1 and len(report['clipped_regions'])==2
    assert len(report['near_edge_regions'])==2 and len(report['suspicious_overlaps'])>=1
    quality=summarize(parse_config(doc)); assert quality['maximum_iou']==1 and quality['pairs_for_review']


def test_generator_reads_only_train_annotations_and_refuses_overwrite(tmp_path):
    root=tmp_path/'dataset'; folder=root/'train';folder.mkdir(parents=True)
    cv2.imwrite(str(folder/REFERENCE),np.zeros((320,320,3),dtype=np.uint8))
    (folder/'_annotations.coco.json').write_text(json.dumps(fake_coco()),encoding='utf8')
    splits=tmp_path/'dates.json';splits.write_text(json.dumps({'2012-10-12':'train'}),encoding='utf8')
    config=tmp_path/'out'/'config.json';report=tmp_path/'out'/'report.json'
    generate(root,splits,config,report)
    assert len(json.loads(config.read_text(encoding='utf8'))['regions'])==2
    assert not (root/'valid').exists() and not (root/'test').exists()
    before=config.read_bytes()
    with pytest.raises(FileExistsError): generate(root,splits,config,report)
    assert config.read_bytes()==before


def test_camera_gate_detects_wrong_view_and_shift():
    frame=np.random.default_rng(9).integers(0,256,(320,320,3),dtype=np.uint8)
    assert check_view(frame,frame)['inliers']>=30
    with pytest.raises(ValueError): check_view(frame,np.zeros_like(frame))
    shifted=cv2.warpAffine(frame,np.float32([[1,0,10],[0,1,0]]),(320,320))
    with pytest.raises(ValueError,match='incompatible'): check_view(frame,shifted)
    with pytest.raises(ValueError): check_view(frame,frame[:-1])


def test_demo_without_any_coco_files(tmp_path):
    root=tmp_path/'dataset'; (root/'train').mkdir(parents=True)
    rng=np.random.default_rng(42); image=rng.integers(0,256,(320,320,3),dtype=np.uint8)
    paths=[]
    for name in ('ref.png','other1.png','other2.png'):
        path=root/'train'/name;cv2.imwrite(str(path),image);paths.append(path)
    cfg={'reference':{'camera_id':'cam','image':'train/ref.png','width':320,'height':320},'regions':[{'id':'P001','type':'rectangle','x':20,'y':20,'width':30,'height':30}]}
    config=tmp_path/'config.json';config.write_text(json.dumps(cfg),encoding='utf8')
    output=tmp_path/'demo';run(root,config,paths[1:],output)
    assert len(list(output.glob('*/P001.png')))==3
    assert len(list(output.glob('*/grille.png')))==3
    assert cv2.imread(str(output/'ref'/'P001.png')).shape==(96,96,3)
    assert not list(root.rglob('*annotations*'))
