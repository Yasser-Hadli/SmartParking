"""Image-only review of the fixed configuration on other Train dates."""
import argparse
import json
import re
from pathlib import Path

import cv2

from smartparking.demo_fixed import check_view, make_grid
from smartparking.localization import draw_regions, extract_spots, load_config


def review(dataset, config_path, dates_path, image_paths, output):
    root=dataset.resolve();out=output.resolve();cfg=load_config(config_path)
    protected=[root,Path('data/processed').resolve(),Path('data/experiment_v1').resolve(),Path('data/processed_partial').resolve()]
    if any(out==p or p in out.parents or out in p.parents for p in protected): raise ValueError('Sortie dans les donnees protegees')
    if out.exists() and any(out.iterdir()): raise ValueError('Dossier de sortie non vide')
    dates=json.loads(dates_path.read_text(encoding='utf8'));reference=cv2.imread(str(root/cfg.reference_image),cv2.IMREAD_COLOR)
    if reference is None: raise ValueError('Reference introuvable')
    extract_spots(reference,cfg)
    inputs=[]; seen_dates=set()
    for raw in image_paths:
        path=Path(raw).resolve()
        if path.parent != (root/'train').resolve(): raise ValueError('Image hors du Train original')
        date=path.name[:10]
        if not re.fullmatch(r'\d{4}-\d{2}-\d{2}',date) or dates.get(date)!='train' or date==Path(cfg.reference_image).name[:10] or date in seen_dates: raise ValueError('Date non Train, reference ou dupliquee')
        seen_dates.add(date);image=cv2.imread(str(path),cv2.IMREAD_COLOR)
        if image is None: raise ValueError('Image illisible')
        inputs.append((path,date,image))
    if len(inputs)<2: raise ValueError('Au moins deux journees Train differentes requises')
    out.mkdir(parents=True,exist_ok=True); results=[]
    for path,date,image in inputs:
        try:
            metrics=check_view(reference,image);status='accepte';reason=''
        except ValueError as exc:
            metrics=None;status='rejete';reason=str(exc)
        # These overlays are QC diagnostics, never predictions or validated regions.
        if image.shape==reference.shape:
            vis=draw_regions(image,cfg)
            cv2.rectangle(vis,(0,0),(cfg.width,26),(255,255,255),-1)
            text=f'{date} {status.upper()} : CONTROLE UNIQUEMENT'
            cv2.putText(vis,text,(5,18),cv2.FONT_HERSHEY_SIMPLEX,.47,(0,0,0),1,cv2.LINE_AA)
            if not cv2.imwrite(str(out/f'contours_{date}_{status}.png'),vis): raise OSError('Ecriture impossible')
            if status=='accepte':
                if not cv2.imwrite(str(out/f'grille_{date}.png'),make_grid(extract_spots(image,cfg))): raise OSError('Ecriture impossible')
        results.append({'image':str(path),'original_split':'train','experimental_split':dates[date],'date':date,'status':status,'reason':reason,'metrics':metrics})
    (out/'rapport_journees.json').write_text(json.dumps({'reference':cfg.reference_image,'results':results,'note':'Verification sur pixels, aucune lecture COCO ; les rejets ne prouvent pas une autre camera.'},ensure_ascii=False,indent=2),encoding='utf8')
    print(f"{len(results)} journees : {sum(r['status']=='accepte' for r in results)} acceptees, {sum(r['status']=='rejete' for r in results)} rejetees.")


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--date-splits',type=Path,default=Path('data/processed/date_splits.json'));p.add_argument('--images',nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    review(a.dataset,a.config,a.date_splits,a.images,a.output)

if __name__=='__main__':main()
