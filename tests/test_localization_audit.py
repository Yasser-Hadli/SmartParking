import csv
import json
import subprocess
import sys

import cv2
import numpy as np
import pytest

from smartparking.localization import extract_spots, parse_config
from smartparking.localization_audit import audit, candidates, clipped_coco_box, iou, registration


def config_document(width=80,height=80):
    return {'reference':{'camera_id':'camera_a','image':'train/ref.jpg','width':width,'height':height},'regions':[{'id':'P1','type':'rectangle','x':10,'y':10,'width':20,'height':20}]}


def test_camera_assertion_and_dimension_checks():
    cfg=parse_config(config_document()); frame=np.zeros((80,80,3),np.uint8)
    assert len(extract_spots(frame,cfg,camera_id='camera_a'))==1
    assert len(extract_spots(frame,cfg))==1  # Backward compatibility; no identity check.
    with pytest.raises(ValueError,match='camera'): extract_spots(frame,cfg,camera_id='camera_b')
    with pytest.raises(ValueError,match='camera'): extract_spots(frame,cfg,camera_id='')
    with pytest.raises(ValueError,match='Dimensions'): extract_spots(np.zeros((81,80,3),np.uint8),cfg,camera_id='camera_a')


def test_clean_cli_rejection(tmp_path):
    image=tmp_path/'image.png'; config=tmp_path/'config.json'; output=tmp_path/'output'
    cv2.imwrite(str(image),np.zeros((81,80,3),np.uint8)); config.write_text(json.dumps(config_document()),encoding='utf8')
    cmd=[sys.executable,'-m','smartparking.localization','--image',str(image),'--config',str(config),'--output',str(output)]
    result=subprocess.run(cmd,capture_output=True,text=True)
    assert result.returncode==2 and 'Dimensions incompatibles' in result.stderr and 'Traceback' not in result.stderr
    assert not output.exists()
    cv2.imwrite(str(image),np.zeros((80,80,3),np.uint8))
    result=subprocess.run(cmd+['--camera-id','camera_b'],capture_output=True,text=True)
    assert result.returncode==2 and 'camera declare incompatible' in result.stderr and not output.exists()


def test_bbox_iou_clipping_and_matching():
    assert iou((0,0,10,10),(0,0,10,10))==1
    assert iou((0,0,10,10),(20,20,30,30))==0
    assert iou((0,0,10,10),(5,0,15,10))==pytest.approx(1/3)
    assert clipped_coco_box([-1.2,1.5,5,4],20,20)==(0,1,4,6)
    assert clipped_coco_box([0,0,-1,3],20,20) is None
    assert clipped_coco_box([0,0,float('nan'),3],20,20) is None
    anns=[{'id':7,'bbox':[3,3,3,3]}, {'id':9,'bbox':[0,0,10,10]}]
    ranked=candidates((0,0,10,10),anns,20,20)
    assert ranked[0][1]=='9' and ranked[0][0]==1


def test_registration_synthetic_translation():
    rng=np.random.default_rng(42); gray=rng.integers(0,256,(320,320),dtype=np.uint8)
    image=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    moved=cv2.warpAffine(image,np.float32([[1,0,3],[0,1,2]]),(320,320))
    cfg=parse_config({'reference':{'camera_id':'c','image':'ref.jpg','width':320,'height':320},'regions':[{'id':'p','type':'rectangle','x':100,'y':100,'width':30,'height':30}]})
    result=registration(image,moved,cfg.regions)
    assert result['status']=='estimated' and result['inliers']>=10
    assert result['estimated_region_center_shift']['p']['dx']==pytest.approx(3,abs=.6)
    assert result['estimated_region_center_shift']['p']['dy']==pytest.approx(2,abs=.6)


def test_audit_reads_bbox_only_and_keeps_inference_separate(tmp_path):
    root=tmp_path/'dataset'; train=root/'train'; train.mkdir(parents=True); out=tmp_path/'audit'
    imgs=[]; annotations=[]
    for i,name in enumerate(('ref.jpg','two.jpg','three.jpg')):
        cv2.imwrite(str(train/name),np.full((80,80,3),40+i,dtype=np.uint8))
        imgs.append({'id':i,'file_name':name})
        # The audit must not depend on a COCO category or label field.
        annotations.append({'id':i,'image_id':i,'bbox':[8,7,24,26]})
    (train/'_annotations.coco.json').write_text(json.dumps({'images':imgs,'annotations':annotations}),encoding='utf8')
    cfg=tmp_path/'config.json';cfg.write_text(json.dumps(config_document()),encoding='utf8')
    audit(root,cfg,['train/ref.jpg','train/two.jpg','train/three.jpg'],out)
    with (out/'comparaison_coco.csv').open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
    assert len(rows)==3 and all(r['status']=='candidate_only' and r['annotation_id'] for r in rows)
    assert len(list(out.glob('contours_*.png')))==3
    assert len(list(out.glob('comparaison_*.png')))==3
    with pytest.raises(ValueError,match='non vide'): audit(root,cfg,['train/ref.jpg','train/two.jpg','train/three.jpg'],out)
