"""Fixed-coordinate demo: image-only checks and crops, never COCO annotations."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np

from smartparking.localization import draw_regions, extract_spots, load_config


def check_view(reference, frame):
    """Conservative image registration gate, not camera identity certification."""
    if not isinstance(frame,np.ndarray) or frame.shape!=reference.shape or frame.dtype!=np.uint8:
        raise ValueError('Dimensions ou format incompatibles')
    detector=cv2.ORB_create(nfeatures=4000)
    ka,da=detector.detectAndCompute(cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY),None)
    kb,db=detector.detectAndCompute(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),None)
    if da is None or db is None: raise ValueError('Cadrage non verifiable : points insuffisants')
    pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2)
    good=[p[0] for p in pairs if len(p)==2 and p[0].distance<.7*p[1].distance]
    if len(good)<30: raise ValueError('Cadrage non verifiable : correspondances insuffisantes')
    source=np.float32([ka[m.queryIdx].pt for m in good]); dest=np.float32([kb[m.trainIdx].pt for m in good]); cv2.setRNGSeed(12345)
    matrix,mask=cv2.estimateAffinePartial2D(source,dest,method=cv2.RANSAC,ransacReprojThreshold=2)
    if matrix is None or mask is None: raise ValueError('Cadrage non verifiable : recalage impossible')
    inside=mask.ravel().astype(bool); n=int(inside.sum())
    if n<30 or n/len(good)<.35: raise ValueError('Cadrage non verifiable : correspondances coherentes insuffisantes')
    errors=np.linalg.norm(source@matrix[:,:2].T+matrix[:,2]-dest,axis=1)
    h,w=reference.shape[:2]; corners=np.float32([[0,0],[w-1,0],[0,h-1],[w-1,h-1]])
    shifts=np.linalg.norm(corners@matrix[:,:2].T+matrix[:,2]-corners,axis=1)
    max_shift=float(shifts.max()); residual=float(np.median(errors[inside]))
    if max_shift>4 or residual>1.5: raise ValueError(f'Cadrage incompatible : deplacement estime {max_shift:.2f}px, residu {residual:.2f}px')
    return {'matches':len(good),'inliers':n,'median_residual_px':residual,'max_corner_shift_px':max_shift,'matrix':matrix.tolist()}


def make_grid(crops):
    tiles=[]
    for crop in crops:
        tile=np.full((116,110,3),255,dtype=np.uint8);tile[20:116,7:103]=crop.image
        cv2.putText(tile,crop.id,(8,15),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,0),1,cv2.LINE_AA);tiles.append(tile)
    while len(tiles)%10: tiles.append(np.full((116,110,3),255,np.uint8))
    return np.vstack([np.hstack(tiles[i:i+10]) for i in range(0,len(tiles),10)])


def run(dataset,config_file,inputs,output):
    root=dataset.resolve();output=output.resolve();config=load_config(config_file)
    protected=[root,Path('data/processed').resolve(),Path('data/experiment_v1').resolve(),Path('data/processed_partial').resolve()]
    if any(output==p or p in output.parents or output in p.parents for p in protected): raise ValueError('Sortie dans des donnees protegees')
    if output.exists() and any(output.iterdir()): raise ValueError('Dossier de sortie non vide')
    ref_path=(root/config.reference_image).resolve()
    if root not in ref_path.parents: raise ValueError('Reference hors dataset')
    reference=cv2.imread(str(ref_path),cv2.IMREAD_COLOR)
    if reference is None: raise ValueError('Reference illisible')
    extract_spots(reference,config)
    images=[ref_path]+[Path(p).resolve() for p in inputs]
    if len(images)<3 or len(set(images))!=len(images): raise ValueError('Fournir au moins deux autres images distinctes')
    report=[]; pending=[]
    for path in images:
        img=cv2.imread(str(path),cv2.IMREAD_COLOR)
        if img is None: raise ValueError(f'Image illisible : {path}')
        # This gate only compares image pixels. No JSON annotations are read.
        check=check_view(reference,img)
        crops=extract_spots(img,config)
        stamp=path.stem.split('_jpg.rf.')[0]
        if any(stamp==x[0] for x in pending): raise ValueError('Noms de sortie ambigus')
        pending.append((stamp,img,crops));report.append({'image':str(path),'region_count':len(crops),'compatibility':check})
    output.mkdir(parents=True,exist_ok=True)
    for stem,img,crops in pending:
        dest=output/stem;dest.mkdir()
        for crop in crops:
            if not cv2.imwrite(str(dest/f'{crop.id}.png'),crop.image): raise OSError('Ecriture vignette impossible')
        if not cv2.imwrite(str(dest/'contours.png'),draw_regions(img,config)): raise OSError('Ecriture contours impossible')
        for start in range(0,len(config.regions),20):
            subset=replace(config,regions=config.regions[start:start+20])
            if not cv2.imwrite(str(dest/f'contours_{start+1:03}_{min(start+20,len(config.regions)):03}.png'),draw_regions(img,subset)): raise OSError('Ecriture contours detailles impossible')
        if not cv2.imwrite(str(dest/'grille.png'),make_grid(crops)): raise OSError('Ecriture grille impossible')
    (output/'compatibilite.json').write_text(json.dumps({'config':str(config_file),'images':report,'note':'Seuils heuristiques ; la verification ne certifie pas l identite de camera ou la validite des regions.'},ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'{len(images)} images ; {len(config.regions)} regions chacune ; aucune annotation COCO lue pour cette demonstration.')


def main():
    p=argparse.ArgumentParser(description='Decoupage fixe image seulement avec controle de cadrage.')
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--images',nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();run(args.dataset,args.config,args.images,args.output)

if __name__=='__main__':main()
