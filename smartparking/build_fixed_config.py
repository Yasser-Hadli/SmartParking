"""One-time conversion of a single Train reference's COCO boxes into fixed regions."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import cv2

from smartparking.localization import parse_config

REFERENCE = '2012-10-12_06_57_32_jpg.rf.7a4964cda288c397ef66accc865df322.jpg'


def clip_bbox(bbox, width, height):
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4: return None
    try: x,y,w,h=map(float,bbox)
    except (TypeError,ValueError): return None
    if not all(math.isfinite(v) for v in (x,y,w,h)) or w<=0 or h<=0: return None
    x1,y1=max(0,math.floor(x)),max(0,math.floor(y))
    x2,y2=min(width,math.ceil(x+w)),min(height,math.ceil(y+h))
    return (x1,y1,x2,y2) if x1<x2 and y1<y2 else None


def build_document(coco, reference_name, image_shape, experimental_split):
    if experimental_split!='train': raise ValueError('La date de reference doit appartenir au Train experimental')
    matches=[x for x in coco['images'] if x['file_name']==reference_name]
    if len(matches)!=1: raise ValueError('Image de reference absente ou non unique dans COCO Train')
    image=matches[0]; height,width=image_shape[:2]
    if (image['width'],image['height'])!=(width,height): raise ValueError('Dimensions COCO et image reelle differentes')
    # Membership is defined by the COCO spaces hierarchy, never by occupancy.
    categories=coco['categories']; space_ids={c['id'] for c in categories if c.get('name')=='spaces' or c.get('supercategory')=='spaces'}
    if not space_ids: raise ValueError('Hierarchie spaces absente')
    annotations=[a for a in coco['annotations'] if a['image_id']==image['id']]
    if not annotations: raise ValueError('Aucune annotation pour la reference')
    if any(a['category_id'] not in space_ids for a in annotations): raise ValueError('Categorie annotee hors hierarchie spaces : controle manuel requis')
    ids=[a['id'] for a in annotations]
    if len(set(ids))!=len(ids): raise ValueError('Identifiants d annotations dupliques')
    valid=[]; invalid=[]
    for a in annotations:
        bbox=clip_bbox(a.get('bbox'),width,height)
        if bbox is None:
            invalid.append({'annotation_id':a['id'],'bbox':a.get('bbox')}); continue
        valid.append((bbox,a))
    # Row-major, then geometry and annotation id as tie-breaker. Does not use class labels.
    valid.sort(key=lambda pair:(pair[0][1],pair[0][0],pair[0][3],pair[0][2],str(pair[1]['id'])))
    regions=[]; provenance=[]
    for i,(box,a) in enumerate(valid,1):
        x1,y1,x2,y2=box; rid=f'P{i:03}'
        regions.append({'id':rid,'type':'rectangle','x':x1,'y':y1,'width':x2-x1,'height':y2-y1})
        x,y,w,h=map(float,a['bbox'])
        clipped = x<0 or y<0 or x+w>width or y+h>height
        margin=min(x1,y1,width-x2,height-y2)
        provenance.append({'id':rid,'reference_annotation_id':a['id'],'coco_bbox':a['bbox'],'bbox_xyxy':list(box),'clipped_to_image':clipped,'edge_margin_px':margin,'near_edge':margin<=5,'iscrowd':a.get('iscrowd',0)})
    if not regions: raise ValueError('Aucune boite valide')
    doc={'reference':{'camera_id':'parking_vue_fixe_exemple','image':f'train/{reference_name}','width':width,'height':height},'regions':regions}
    parse_config(doc)
    suspicious=[]
    for i,a in enumerate(provenance):
        ax1,ay1,ax2,ay2=a['bbox_xyxy']; area_a=(ax2-ax1)*(ay2-ay1)
        for b in provenance[i+1:]:
            bx1,by1,bx2,by2=b['bbox_xyxy']; area_b=(bx2-bx1)*(by2-by1)
            intersection=max(0,min(ax2,bx2)-max(ax1,bx1))*max(0,min(ay2,by2)-max(ay1,by1))
            if not intersection: continue
            iou=intersection/(area_a+area_b-intersection); containment=intersection/min(area_a,area_b)
            if iou>=.5 or containment>=.8:
                suspicious.append({'a':a['id'],'b':b['id'],'iou':iou,'intersection_over_smaller':containment})
    report={'reference_original_split':'train','reference_experimental_split':experimental_split,'reference_filename':reference_name,'reference_image_id':image['id'],'source_annotations':len(annotations),'valid_regions':len(regions),'invalid_boxes':invalid,'near_edge_threshold_px':5,'near_edge_regions':[p['id'] for p in provenance if p['near_edge']],'clipped_regions':[p['id'] for p in provenance if p['clipped_to_image']],'crowd_regions':[p['id'] for p in provenance if p['iscrowd']],'overlap_rule':'IoU >= 0.5 or intersection / smaller area >= 0.8','suspicious_overlaps':suspicious,'regions':provenance,'note':'Les alertes sont heuristiques ; une inspection humaine est necessaire.'}
    return doc,report


def generate(dataset, date_splits, config_path, report_path):
    root=dataset.resolve(); config_path=config_path.resolve(); report_path=report_path.resolve()
    protected=[root,Path('data/processed').resolve(),Path('data/experiment_v1').resolve(),Path('data/processed_partial').resolve()]
    for output in (config_path,report_path):
        if any(output==p or p in output.parents for p in protected): raise ValueError('Sortie dans des donnees protegees')
        if output.exists(): raise FileExistsError(f'Sortie existante : {output}')
    if config_path==report_path: raise ValueError('Les fichiers de sortie doivent etre distincts')
    reference=root/'train'/REFERENCE
    image=cv2.imread(str(reference),cv2.IMREAD_COLOR)
    if image is None: raise ValueError('Image de reference Train illisible')
    with date_splits.open(encoding='utf-8') as f: splits=json.load(f)
    date=re.match(r'^\d{4}-\d{2}-\d{2}',REFERENCE).group()
    with (root/'train'/'_annotations.coco.json').open(encoding='utf-8') as f: coco=json.load(f)
    doc,report=build_document(coco,REFERENCE,image.shape,splits.get(date))
    report['source_json']='train/_annotations.coco.json';report['reference_sha256']=hashlib.sha256(reference.read_bytes()).hexdigest()
    config_path.parent.mkdir(parents=True,exist_ok=True);report_path.parent.mkdir(parents=True,exist_ok=True)
    with config_path.open('x',encoding='utf-8') as f: json.dump(doc,f,ensure_ascii=False,indent=2); f.write('\n')
    with report_path.open('x',encoding='utf-8') as f: json.dump(report,f,ensure_ascii=False,indent=2); f.write('\n')
    print(f"{len(doc['regions'])} regions ; {len(report['invalid_boxes'])} invalides ; {len(report['near_edge_regions'])} pres du bord ; {len(report['suspicious_overlaps'])} chevauchements signales.")


def main():
    p=argparse.ArgumentParser(description='Construire une configuration fixe une seule fois depuis COCO Train.')
    p.add_argument('--dataset',required=True,type=Path);p.add_argument('--date-splits',type=Path,default=Path('data/processed/date_splits.json'));p.add_argument('--config-out',type=Path,default=Path('configs/parking_auto.json'));p.add_argument('--report-out',type=Path,default=Path('artifacts/localization/auto_train/rapport_construction.json'))
    a=p.parse_args();generate(a.dataset,a.date_splits,a.config_out,a.report_out)

if __name__=='__main__': main()
