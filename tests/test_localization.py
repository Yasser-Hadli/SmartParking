import copy
import json

import cv2
import numpy as np
import pytest

from smartparking.localization import attach_predictions, draw_regions, extract_spots, load_config, parse_config


@pytest.fixture
def document():
    return {'reference':{'camera_id':'cam','image':'ref.jpg','width':20,'height':16}, 'regions':[
        {'id':'A','type':'rectangle','x':2,'y':3,'width':5,'height':4},
        {'id':'B','type':'polygon','points':[[10,2],[15,2],[14,8],[10,7]]}]}


def test_rectangles_and_polygons_extract_expected_bbox(document):
    config=parse_config(document)
    image=np.arange(16*20*3,dtype=np.uint8).reshape((16,20,3))
    crops=extract_spots(image,config)
    assert [x.id for x in crops]==['A','B']
    assert crops[0].bbox==(2,3,7,7) and crops[1].bbox==(10,2,16,9)
    assert all(x.image.shape==(96,96,3) for x in crops)
    assert np.array_equal(crops[0].image,cv2.resize(image[3:7,2:7],(96,96),interpolation=cv2.INTER_LINEAR))
    assert np.array_equal(crops[1].image,cv2.resize(image[2:9,10:16],(96,96),interpolation=cv2.INTER_LINEAR))
    assert np.array_equal(image,np.arange(16*20*3,dtype=np.uint8).reshape((16,20,3)))


def test_edges_are_valid(document):
    document['regions']=[{'id':'edge','type':'rectangle','x':19,'y':15,'width':1,'height':1}]
    crop=extract_spots(np.zeros((16,20,3),dtype=np.uint8),parse_config(document))[0]
    assert crop.bbox==(19,15,20,16) and crop.image.shape==(96,96,3)


@pytest.mark.parametrize('region',[
    {'id':'A','type':'rectangle','x':-1,'y':0,'width':2,'height':2},
    {'id':'A','type':'rectangle','x':19,'y':0,'width':2,'height':2},
    {'id':'A','type':'rectangle','x':0,'y':0,'width':0,'height':2},
    {'id':'A','type':'rectangle','x':0.5,'y':0,'width':2,'height':2},
    {'id':'A','type':'rectangle','x':True,'y':0,'width':2,'height':2},
    {'id':'../A','type':'rectangle','x':0,'y':0,'width':2,'height':2},
    {'id':'A','type':'polygon','points':[[0,0],[3,3]]},
    {'id':'A','type':'polygon','points':[[0,0],[19,0],[20,5]]},
    {'id':'A','type':'polygon','points':[[0,0],[2,2],[4,4]]},
    {'id':'A','type':'polygon','points':[[0,0],[5,5],[0,4],[4,0]]},
    {'id':'A','type':'circle','x':2,'y':2},
])
def test_invalid_region_rejected(document,region):
    document['regions']=[region]
    with pytest.raises(ValueError): parse_config(document)


def test_invalid_configuration_and_duplicate_ids(document,tmp_path):
    duplicate=copy.deepcopy(document); duplicate['regions'][1]['id']='A'
    with pytest.raises(ValueError): parse_config(duplicate)
    invalid=copy.deepcopy(document); invalid['reference']['width']=0
    with pytest.raises(ValueError): parse_config(invalid)
    with pytest.raises(ValueError): parse_config({'reference':document['reference'],'regions':[]})
    path=tmp_path/'config.json'; path.write_text(json.dumps(document),encoding='utf8')
    assert len(load_config(path).regions)==2
    path.write_text('{bad',encoding='utf8')
    with pytest.raises(json.JSONDecodeError): load_config(path)


def test_dimension_type_and_visualization(document):
    config=parse_config(document); image=np.zeros((16,20,3),dtype=np.uint8)
    visual=draw_regions(image,config)
    assert not visual is image and visual.any() and not image.any()
    for bad in (np.zeros((15,20,3),dtype=np.uint8),np.zeros((16,20),dtype=np.uint8),np.zeros((16,20,3),dtype=np.float32)):
        with pytest.raises(ValueError): extract_spots(bad,config)
        with pytest.raises(ValueError): draw_regions(bad,config)


def test_predictions_only_from_caller(document):
    crops=extract_spots(np.zeros((16,20,3),dtype=np.uint8),parse_config(document))
    assert not hasattr(crops[0],'label')
    labeled=attach_predictions(crops,{'A':np.int64(1),'B':0})
    assert [(x.id,x.label) for x in labeled]==[('A',1),('B',0)]
    for mapping in ({'A':0},{'A':0,'B':1,'C':0},{'A':True,'B':0},{'A':2,'B':0},{'A':.5,'B':0}):
        with pytest.raises(ValueError): attach_predictions(crops,mapping)
