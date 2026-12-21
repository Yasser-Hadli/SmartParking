"""OFFLINE ONLY: compare fixed regions with COCO boxes; never used in inference."""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from smartparking.localization import draw_regions, extract_spots, load_config


def iou(a, b):
    """Intersection-over-union of xyxy boxes with continuous coordinates."""
    ix=max(0., min(a[2],b[2])-max(a[0],b[0])); iy=max(0., min(a[3],b[3])-max(a[1],b[1]))
    inter=ix*iy; area_a=max(0.,a[2]-a[0])*max(0.,a[3]-a[1]); area_b=max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
    union=area_a+area_b-inter
    return inter/union if union else 0.


def clipped_coco_box(bbox, width, height):
    if not isinstance(bbox,(list,tuple)) or len(bbox)!=4: return None
    try: x,y,w,h=map(float,bbox)
    except (TypeError,ValueError): return None
    if not all(map(math.isfinite,(x,y,w,h))) or w<=0 or h<=0: return None
    x1,y1=max(0,math.floor(x)),max(0,math.floor(y)); x2,y2=min(width,math.ceil(x+w)),min(height,math.ceil(y+h))
    return (x1,y1,x2,y2) if x1<x2 and y1<y2 else None


def candidates(fixed_box, annotations, width, height):
    result=[]
    for ann in annotations:
        bbox=ann.get('bbox'); clipped=clipped_coco_box(bbox,width,height)
        if clipped is None: continue
        x,y,w,h=map(float,bbox); box=(x,y,x+w,y+h)
        result.append((iou(fixed_box,box),str(ann['id']),box,clipped))
    return sorted(result,key=lambda c:(-c[0],c[1]))


def registration(reference, image, regions):
    """Estimate image-level transform from ORB matches, not physical space IDs."""
    cv2.setRNGSeed(12345)
    orb=cv2.ORB_create(nfeatures=4000)
    key0,desc0=orb.detectAndCompute(cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY),None)
    key1,desc1=orb.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),None)
    if desc0 is None or desc1 is None: return {'status':'insufficient_features'}
    pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc0,desc1,k=2)
    matches=[pair[0] for pair in pairs if len(pair)==2 and pair[0].distance<.7*pair[1].distance]
    if len(matches)<4: return {'status':'insufficient_matches','matches':len(matches)}
    source=np.float32([key0[m.queryIdx].pt for m in matches]); target=np.float32([key1[m.trainIdx].pt for m in matches])
    transform,mask=cv2.estimateAffinePartial2D(source,target,method=cv2.RANSAC,ransacReprojThreshold=2)
    if transform is None or mask is None: return {'status':'estimation_failed','matches':len(matches)}
    keep=mask.ravel().astype(bool)
    if not keep.any(): return {'status':'no_inliers','matches':len(matches)}
    residual=np.linalg.norm(source@transform[:,:2].T+transform[:,2]-target,axis=1)
    raw=np.linalg.norm(source-target,axis=1)
    shifts={}
    for r in regions:
        x1,y1,x2,y2=r.bbox; center=np.array([(x1+x2)/2,(y1+y2)/2])
        delta=transform[:,:2]@center+transform[:,2]-center
        shifts[r.id]={'dx':float(delta[0]),'dy':float(delta[1]),'pixels':float(np.linalg.norm(delta))}
    return {'status':'estimated','matches':len(matches),'inliers':int(keep.sum()),'median_keypoint_displacement_px':float(np.median(raw[keep])),'median_fit_residual_px':float(np.median(residual[keep])),'matrix':transform.tolist(),'estimated_region_center_shift':shifts}


def audit(dataset, config_path, images, output):
    cfg=load_config(config_path); dataset=dataset.resolve(); output=output.resolve()
    protected=[dataset,Path('data/processed').resolve(),Path('data/experiment_v1').resolve(),Path('data/processed_partial').resolve()]
    if any(output==p or p in output.parents or output in p.parents for p in protected): raise ValueError('Repertoire de sortie dans ou au-dessus de donnees protegees')
    if output.exists() and any(output.iterdir()): raise ValueError('Repertoire de sortie non vide')
    if len(images)<3: raise ValueError('Au moins trois images requises')
    refs=[]
    for rel in images:
        path=Path(rel)
        if path.is_absolute() or len(path.parts)!=2 or path.parts[0] not in ('train','valid','test'): raise ValueError('Image attendue sous split/nom.jpg')
        source=(dataset/path).resolve()
        if dataset not in source.parents or not source.is_file(): raise ValueError(f'Image introuvable : {source}')
        im=cv2.imread(str(source),cv2.IMREAD_COLOR)
        extract_spots(im,cfg)  # validate dimensions before creating any output
        refs.append((path,im))
    if len({str(x[0]) for x in refs})!=len(refs): raise ValueError('Images distinctes requises')
    ref_matches=[im for path,im in refs if path.as_posix()==Path(cfg.reference_image).as_posix()]
    if len(ref_matches)!=1: raise ValueError('Inclure exactement une fois image de reference du JSON')
    reference=ref_matches[0]
    coco_by_split={}
    for split in {p.parts[0] for p,_ in refs}:
        with (dataset/split/'_annotations.coco.json').open(encoding='utf-8') as f: coco=json.load(f)
        ids={im['file_name']:im['id'] for im in coco['images']}
        needed={ids[p.name] for p,_ in refs if p.parts[0]==split and p.name in ids}
        by_image={i:[] for i in needed}
        for ann in coco['annotations']:
            if ann['image_id'] in needed:
                # Only identity and bbox are retained; category and labels are ignored.
                by_image[ann['image_id']].append({'id':ann['id'],'bbox':ann['bbox']})
        coco_by_split[split]=(ids,by_image)
    output.mkdir(parents=True,exist_ok=True); allrows=[]; alignments={}
    for path,image in refs:
        ids,by_image=coco_by_split[path.parts[0]]
        if path.name not in ids: raise ValueError(f'Image sans entree COCO : {path}')
        annotation_list=by_image[ids[path.name]]
        alignments[path.as_posix()]=registration(reference,image,cfg.regions)
        stem=path.stem.split('_jpg.rf.')[0]
        if not cv2.imwrite(str(output/f'contours_{stem}.png'),draw_regions(image,cfg)): raise OSError('Ecriture des contours impossible')
        spots=extract_spots(image,cfg); tiles=[]
        for spot in spots:
            ranked=candidates(spot.bbox,annotation_list,cfg.width,cfg.height)
            if not ranked or ranked[0][0]<=0:
                allrows.append({'image':path.as_posix(),'region':spot.id,'status':'no_overlap'}); continue
            score,annotation_id,box,clip=ranked[0]; x1,y1,x2,y2=clip
            crop=image[y1:y2,x1:x2]; crop=cv2.resize(crop,(96,96),interpolation=cv2.INTER_AREA if x2-x1>96 or y2-y1>96 else cv2.INTER_LINEAR)
            fixed=spot.bbox; fx,fy=(fixed[0]+fixed[2])/2,(fixed[1]+fixed[3])/2; bx,by=(box[0]+box[2])/2,(box[1]+box[3])/2
            row={'image':path.as_posix(),'region':spot.id,'status':'candidate_only','annotation_id':annotation_id,'iou':score,'second_iou':ranked[1][0] if len(ranked)>1 else None,'fixed_bbox':list(fixed),'coco_bbox_xyxy':list(box),'fixed_width':fixed[2]-fixed[0],'fixed_height':fixed[3]-fixed[1],'coco_width':box[2]-box[0],'coco_height':box[3]-box[1],'center_dx_fixed_minus_coco':fx-bx,'center_dy_fixed_minus_coco':fy-by,'fixed_vs_coco_height_ratio':(fixed[3]-fixed[1])/(box[3]-box[1])}
            allrows.append(row)
            tile=np.full((128,220,3),255,np.uint8); tile[25:121,5:101]=spot.image; tile[25:121,119:215]=crop
            cv2.putText(tile,f'{spot.id} fixe',(5,16),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,0),1)
            cv2.putText(tile,f'COCO {score:.2f}',(119,16),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,0),1)
            tiles.append(tile)
        if tiles and not cv2.imwrite(str(output/f'comparaison_{stem}.png'),np.vstack(tiles)): raise OSError('Ecriture de la comparaison impossible')
    fields=['image','region','status','annotation_id','iou','second_iou','fixed_bbox','coco_bbox_xyxy','fixed_width','fixed_height','coco_width','coco_height','center_dx_fixed_minus_coco','center_dy_fixed_minus_coco','fixed_vs_coco_height_ratio']
    with (output/'comparaison_coco.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(allrows)
    report={'mode':'audit hors inference ; aucune etiquette utilisee','config':str(config_path),'reference':cfg.reference_image,'regions':[r.id for r in cfg.regions],'alignements':alignments,'comparaisons':len(allrows),'sans_chevauchement':sum(r['status']=='no_overlap' for r in allrows),'candidats_meme_annotation':{},'mise_en_garde':'La correspondance est un candidat IoU maximal, pas une identification physique validee ; un meme candidat peut etre attribue plusieurs fois.'}
    for path,_ in refs:
        matches=[r['annotation_id'] for r in allrows if r['image']==path.as_posix() and r['status']=='candidate_only']
        report['candidats_meme_annotation'][path.as_posix()]=len(matches)-len(set(matches))
    (output/'rapport.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f"Audit termine : {len(refs)} images, {len(allrows)} comparaisons, {report['sans_chevauchement']} sans chevauchement.")


def main():
    p=argparse.ArgumentParser(description='Audit hors inference : comparer des regions fixes a COCO.')
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--images',nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();audit(args.dataset,args.config,args.images,args.output)

if __name__=='__main__':main()
