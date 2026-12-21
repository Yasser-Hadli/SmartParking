"""Geometry-only quality flags for fixed regions; no image or COCO labels."""
import argparse
import json
from pathlib import Path

from smartparking.localization import load_config


def summarize(config, threshold=.15, edge=5):
    if not 0<=threshold<=1 or edge<0: raise ValueError('Seuil invalide')
    margins={r.id:min(r.bbox[0],r.bbox[1],config.width-r.bbox[2],config.height-r.bbox[3]) for r in config.regions}
    all_pairs=[]
    for i,a in enumerate(config.regions):
        ax,ay,bx,by=a.bbox; area=(bx-ax)*(by-ay)
        for b in config.regions[i+1:]:
            x,y,z,t=b.bbox; overlap=max(0,min(bx,z)-max(ax,x))*max(0,min(by,t)-max(ay,y)); area_b=(z-x)*(t-y)
            if overlap: all_pairs.append({'a':a.id,'b':b.id,'iou':overlap/(area+area_b-overlap),'intersection_over_smaller':overlap/min(area,area_b)})
    return {'bbox_approximation_for_polygons':True,'region_count':len(config.regions),'edge_threshold_px':edge,'minimum_margin_px':min(margins.values()),'near_edge_regions':[k for k,v in margins.items() if v<=edge],'overlapping_pairs':len(all_pairs),'maximum_iou':max((p['iou'] for p in all_pairs),default=0),'iou_review_threshold':threshold,'pairs_for_review':[p for p in all_pairs if p['iou']>=threshold], 'note':'Alertes geometriques heuristiques, pas de preuve de doublon ni de validite physique.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve()
    for protected in (Path('data/processed').resolve(),Path('data/experiment_v1').resolve(),Path('data/processed_partial').resolve()):
        if out==protected or protected in out.parents: raise ValueError('Sortie dans des donnees protegees')
    if out.exists(): raise FileExistsError(out)
    report=summarize(load_config(a.config));out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(report,f,ensure_ascii=False,indent=2);f.write('\n')
    print(f"{report['overlapping_pairs']} paires se chevauchent ; {len(report['pairs_for_review'])} a revoir (IoU >= {report['iou_review_threshold']}).")

if __name__=='__main__':main()
