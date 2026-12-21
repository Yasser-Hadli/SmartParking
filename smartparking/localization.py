"""Fixed-camera region validation, extraction, and prediction integration.

No dataset annotations are read by this module.
"""
import argparse
import json
from numbers import Integral
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np


@dataclass(frozen=True)
class Region:
    id: str
    polygon: tuple[tuple[int, int], ...]
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2; end exclusive


@dataclass(frozen=True)
class Configuration:
    width: int
    height: int
    camera_id: str
    reference_image: str
    regions: tuple[Region, ...]


@dataclass(frozen=True)
class SpotCrop:
    id: str
    image: np.ndarray
    bbox: tuple[int, int, int, int]


@dataclass(frozen=True)
class ClassifiedSpot:
    id: str
    image: np.ndarray
    bbox: tuple[int, int, int, int]
    label: int


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _intersection(a, b, c, d):
    def cross(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
    def on_segment(p, q, r):
        return min(p[0],r[0]) <= q[0] <= max(p[0],r[0]) and min(p[1],r[1]) <= q[1] <= max(p[1],r[1])
    ab_c, ab_d, cd_a, cd_b = cross(a,b,c),cross(a,b,d),cross(c,d,a),cross(c,d,b)
    if ((ab_c > 0 and ab_d < 0) or (ab_c < 0 and ab_d > 0)) and ((cd_a > 0 and cd_b < 0) or (cd_a < 0 and cd_b > 0)): return True
    return (ab_c == 0 and on_segment(a,c,b)) or (ab_d == 0 and on_segment(a,d,b)) or (cd_a == 0 and on_segment(c,a,d)) or (cd_b == 0 and on_segment(c,b,d))


def parse_config(data):
    if not isinstance(data, dict): raise ValueError('Configuration JSON attendue sous forme objet')
    ref=data.get('reference'); regions=data.get('regions')
    if not isinstance(ref,dict): raise ValueError('reference manquante')
    width,height=ref.get('width'),ref.get('height')
    if not _integer(width) or not _integer(height) or width<=0 or height<=0: raise ValueError('Dimensions de reference invalides')
    camera=ref.get('camera_id'); reference=ref.get('image')
    if not isinstance(camera,str) or not camera.strip() or not isinstance(reference,str) or not reference.strip(): raise ValueError('camera_id et image de reference requis')
    if not isinstance(regions,list) or not regions: raise ValueError('Au moins une region est requise')
    parsed=[]; seen=set()
    for region in regions:
        if not isinstance(region,dict): raise ValueError('Region invalide')
        identifier=region.get('id')
        if not isinstance(identifier,str) or not identifier.strip() or identifier in seen or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in identifier): raise ValueError('Identifiant invalide ou duplique')
        seen.add(identifier)
        if region.get('type') == 'rectangle':
            values=[region.get(k) for k in ('x','y','width','height')]
            if not all(_integer(v) for v in values): raise ValueError(f'{identifier}: rectangle non entier')
            x,y,w,h=values
            if x<0 or y<0 or w<=0 or h<=0 or x+w>width or y+h>height: raise ValueError(f'{identifier}: rectangle hors limites ou vide')
            polygon=((x,y),(x+w-1,y),(x+w-1,y+h-1),(x,y+h-1)); bbox=(x,y,x+w,y+h)
        elif region.get('type') == 'polygon':
            points=region.get('points')
            if not isinstance(points,list) or len(points)<3: raise ValueError(f'{identifier}: polygone incomplet')
            if any(not isinstance(pt,list) or len(pt)!=2 or not all(_integer(v) for v in pt) for pt in points): raise ValueError(f'{identifier}: points non entiers')
            polygon=tuple(tuple(pt) for pt in points)
            if len(set(polygon)) != len(polygon) or any(x<0 or x>=width or y<0 or y>=height for x,y in polygon): raise ValueError(f'{identifier}: sommets dupliques ou hors limites')
            area=sum(polygon[i][0]*polygon[(i+1)%len(polygon)][1]-polygon[(i+1)%len(polygon)][0]*polygon[i][1] for i in range(len(polygon)))
            if area == 0: raise ValueError(f'{identifier}: polygone de surface nulle')
            n=len(polygon)
            for i in range(n):
                for j in range(i+1,n):
                    if j==i+1 or (i==0 and j==n-1): continue
                    if _intersection(polygon[i],polygon[(i+1)%n],polygon[j],polygon[(j+1)%n]): raise ValueError(f'{identifier}: polygone auto-intersecte')
            xs=[p[0] for p in polygon]; ys=[p[1] for p in polygon]; bbox=(min(xs),min(ys),max(xs)+1,max(ys)+1)
        else: raise ValueError(f'{identifier}: type de region inconnu')
        parsed.append(Region(identifier,polygon,bbox))
    return Configuration(width,height,camera,reference,tuple(parsed))


def load_config(path):
    with Path(path).open(encoding='utf-8') as f: return parse_config(json.load(f))


def extract_spots(image, config, *, camera_id=None):
    """Extract regions; optional camera_id is a caller assertion, not detection."""
    if camera_id is not None and (not isinstance(camera_id, str) or camera_id != config.camera_id):
        raise ValueError('Identifiant de camera declare incompatible avec la configuration')
    if not isinstance(image,np.ndarray) or image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8: raise ValueError('Image BGR uint8 a trois canaux requise')
    if image.shape[:2] != (config.height,config.width): raise ValueError('Dimensions incompatibles avec la camera de reference')
    result=[]
    for region in config.regions:
        x1,y1,x2,y2=region.bbox
        crop=cv2.resize(image[y1:y2,x1:x2],(96,96),interpolation=cv2.INTER_AREA if x2-x1>96 or y2-y1>96 else cv2.INTER_LINEAR)
        result.append(SpotCrop(region.id,crop,region.bbox))
    return result


def attach_predictions(spots, predictions: Mapping[str, int]):
    """Attach only caller-supplied labels, 0=free and 1=occupied; no inference."""
    if not isinstance(predictions,Mapping): raise ValueError('Un mapping id -> classe est requis')
    ids=[spot.id for spot in spots]
    if len(set(ids))!=len(ids) or set(predictions)!=set(ids): raise ValueError('Les identifiants des predictions doivent correspondre exactement aux vignettes')
    if any(not isinstance(value,Integral) or isinstance(value,(bool,np.bool_)) or value not in (0,1) for value in predictions.values()): raise ValueError('Classes autorisees: entiers 0 et 1')
    return [ClassifiedSpot(spot.id,spot.image,spot.bbox,int(predictions[spot.id])) for spot in spots]


def draw_regions(image,config):
    # Reuse validation so visualization cannot silently use an incompatible frame.
    if not isinstance(image,np.ndarray) or image.ndim!=3 or image.shape != (config.height,config.width,3) or image.dtype!=np.uint8: raise ValueError('Image incompatible')
    out=image.copy()
    for region in config.regions:
        contour=np.array(region.polygon,dtype=np.int32).reshape((-1,1,2))
        cv2.polylines(out,[contour],True,(0,230,255),1,cv2.LINE_AA)
        x,y,_,_=region.bbox
        cv2.putText(out,region.id,(x,max(10,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.33,(0,0,0),2,cv2.LINE_AA)
        cv2.putText(out,region.id,(x,max(10,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.33,(255,255,255),1,cv2.LINE_AA)
    return out


def main():
    parser=argparse.ArgumentParser(description='Decoupage par regions fixes : aucune prediction.')
    parser.add_argument('--image',type=Path,required=True); parser.add_argument('--config',type=Path,required=True); parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--camera-id', help='Identifiant declare par la source ; ne detecte pas la camera')
    args=parser.parse_args()
    try:
        config=load_config(args.config)
        image=cv2.imread(str(args.image),cv2.IMREAD_COLOR)
        if image is None: raise ValueError(f'Image illisible : {args.image}')
        crops=extract_spots(image,config,camera_id=args.camera_id)
    except (ValueError, OSError) as exc:
        parser.exit(2, f'Erreur de localisation : {exc}\n')
    out=args.output.resolve()
    # Explicitly reject outputs overlapping the user's protected data.
    for protected in (Path('data/processed').resolve(),Path('data/experiment_v1').resolve(),Path('data/processed_partial').resolve()):
        if out==protected or protected in out.parents or out in protected.parents: raise ValueError('Sortie dans ou au-dessus de donnees protegees')
    if out.exists() and any(out.iterdir()): raise ValueError(f'Sortie non vide : {out}')
    out.mkdir(parents=True,exist_ok=True)
    for crop in crops:
        path=out/f'{crop.id}.png'
        if not cv2.imwrite(str(path),crop.image): raise OSError(f'Ecriture impossible : {path}')
    if not cv2.imwrite(str(out/'contours.jpg'),draw_regions(image,config)): raise OSError('Ecriture des contours impossible')
    (out/'regions.json').write_text(json.dumps([{'id':x.id,'bbox_xyxy_exclusive':x.bbox,'filepath':x.id+'.png'} for x in crops],ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'{len(crops)} vignettes generees dans {out} ; aucune prediction.')

if __name__=='__main__': main()
