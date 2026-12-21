"""Draw rectangles on a reference image with the mouse; never reads COCO."""
import argparse
import json
from pathlib import Path

import cv2

from smartparking.localization import parse_config


def main():
    p=argparse.ArgumentParser(description='Dessiner des rectangles : glisser gauche, u annuler, s sauvegarder, q quitter.')
    p.add_argument('--image',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--camera-id',required=True)
    args=p.parse_args(); image=cv2.imread(str(args.image),cv2.IMREAD_COLOR)
    if image is None: raise ValueError(f'Image illisible : {args.image}')
    output=args.output.resolve()
    for protected in (Path('data/processed').resolve(),Path('data/experiment_v1').resolve(),Path('data/processed_partial').resolve()):
        if output==protected or protected in output.parents: raise ValueError('Fichier de sortie dans des donnees protegees')
    if output.exists(): raise FileExistsError(f'Choisir un nouveau fichier : {output}')
    height,width=image.shape[:2]; regions=[]; state={'start':None,'cursor':None}
    def on_mouse(event,x,y,flags,param):
        x=min(max(x,0),width-1); y=min(max(y,0),height-1)
        if event==cv2.EVENT_LBUTTONDOWN: state['start']=(x,y); state['cursor']=(x,y)
        elif event==cv2.EVENT_MOUSEMOVE and state['start'] is not None: state['cursor']=(x,y)
        elif event==cv2.EVENT_LBUTTONUP and state['start'] is not None:
            sx,sy=state['start']; x1,x2=sorted((sx,x)); y1,y2=sorted((sy,y))
            if x2>x1 and y2>y1:
                regions.append({'id':f'P{len(regions)+1:03}', 'type':'rectangle','x':x1,'y':y1,'width':x2-x1+1,'height':y2-y1+1})
            state['start']=None; state['cursor']=None
    window='SmartParking : glisser / u annuler / s sauvegarder / q quitter'
    cv2.namedWindow(window,cv2.WINDOW_AUTOSIZE); cv2.setMouseCallback(window,on_mouse)
    try:
        while True:
            view=image.copy()
            for r in regions:
                x,y=r['x'],r['y']; cv2.rectangle(view,(x,y),(x+r['width']-1,y+r['height']-1),(0,230,255),1)
                cv2.putText(view,r['id'],(x,max(y-3,10)),cv2.FONT_HERSHEY_SIMPLEX,.35,(255,255,255),1,cv2.LINE_AA)
            if state['start'] is not None and state['cursor'] is not None: cv2.rectangle(view,state['start'],state['cursor'],(0,255,0),1)
            cv2.imshow(window,view); key=cv2.waitKey(20)&0xff
            if key==ord('u') and regions: regions.pop()
            elif key==ord('q') or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1: break
            elif key==ord('s'):
                if not regions:
                    print('Dessinez au moins une region avant de sauvegarder.',flush=True); continue
                document={'reference':{'camera_id':args.camera_id,'image':str(args.image),'width':width,'height':height},'regions':regions}
                parse_config(document); output.parent.mkdir(parents=True,exist_ok=True)
                with output.open('x',encoding='utf-8') as f: json.dump(document,f,ensure_ascii=False,indent=2)
                print(f'{len(regions)} regions sauvegardees : {output}',flush=True); break
    finally:
        cv2.destroyAllWindows()

if __name__=='__main__': main()
