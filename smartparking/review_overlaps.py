"""Create a numbered review board of overlapping fixed-coordinate regions."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from smartparking.localization import load_config
from smartparking.region_quality import summarize


def create_review(config_path, image_path, output):
    cfg=load_config(config_path); image=cv2.imread(str(image_path),cv2.IMREAD_COLOR)
    if image is None or image.shape!=(cfg.height,cfg.width,3): raise ValueError('Image de reference illisible ou de taille incompatible')
    out=output.resolve()
    for protected in (Path('data/processed').resolve(),Path('data/experiment_v1').resolve(),Path('data/processed_partial').resolve()):
        if out==protected or protected in out.parents or out in protected.parents: raise ValueError('Sortie dans les donnees protegees')
    if out.exists() and any(out.iterdir()): raise ValueError('Sortie non vide')
    pairs=summarize(cfg)['pairs_for_review']; regions={r.id:r for r in cfg.regions}
    if not pairs: raise ValueError('Aucune paire a presenter')
    tiles=[]
    for num,p in enumerate(pairs,1):
        a,b=regions[p['a']],regions[p['b']]; boxes=[a.bbox,b.bbox]
        x1=max(0,min(z[0] for z in boxes)-12);y1=max(0,min(z[1] for z in boxes)-12)
        x2=min(cfg.width,max(z[2] for z in boxes)+12);y2=min(cfg.height,max(z[3] for z in boxes)+12)
        scene=image[y1:y2,x1:x2].copy()
        for region,color in ((a,(0,220,255)),(b,(230,60,230))):
            pts=np.array([(x-x1,y-y1) for x,y in region.polygon],np.int32).reshape((-1,1,2));cv2.polylines(scene,[pts],True,color,1,cv2.LINE_AA)
        scale=min(300/scene.shape[1],180/scene.shape[0]); resized=cv2.resize(scene,(max(1,round(scene.shape[1]*scale)),max(1,round(scene.shape[0]*scale))),interpolation=cv2.INTER_NEAREST)
        tile=np.full((220,320,3),245,np.uint8);tile[30:30+resized.shape[0],(320-resized.shape[1])//2:(320-resized.shape[1])//2+resized.shape[1]]=resized
        cv2.putText(tile,f"{num:02d}  {a.id} / {b.id}  IoU {p['iou']:.3f}",(7,19),cv2.FONT_HERSHEY_SIMPLEX,.46,(0,0,0),1,cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles)%4: tiles.append(np.full((220,320,3),245,np.uint8))
    sheet=np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)])
    out.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(out/'planche_recouvrements.png'),sheet): raise OSError('Ecriture de planche impossible')
    with (out/'tableau_iou.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['numero','region_a','region_b','iou','intersection_sur_plus_petite']);w.writeheader()
        for i,p in enumerate(pairs,1):w.writerow({'numero':i,'region_a':p['a'],'region_b':p['b'],'iou':f"{p['iou']:.6f}",'intersection_sur_plus_petite':f"{p['intersection_over_smaller']:.6f}"})
    print(f"{len(pairs)} paires, {len({p[k] for p in pairs for k in ('a','b')})} regions, seuil IoU >= 0.15.")


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--image',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();create_review(a.config,a.image,a.output)

if __name__=='__main__':main()
