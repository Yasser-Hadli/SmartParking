"""Copy the six Train frames needed for the documented, image-only demos."""
import argparse
import json
from pathlib import Path
import shutil

FRAMES=(
    '2012-10-12_06_57_32_jpg.rf.7a4964cda288c397ef66accc865df322.jpg',
    '2012-09-12_06_05_16_jpg.rf.aa059af912ba1103c6fd330f06b04e3d.jpg',
    '2012-10-13_07_03_36_jpg.rf.6fe192258cf5caa5a3b45feff15cc183.jpg',
    '2012-10-31_06_22_58_jpg.rf.2821758721554c7f2d8166f5e44203b0.jpg',
    '2012-09-14_13_21_22_jpg.rf.709b39265544413ef6f3510062c606dd.jpg',
    '2012-10-11_13_36_46_jpg.rf.eae960af261bb0c1758cfd144d1d8682.jpg',
)


def export_frames(dataset, dates_path, output, frames=FRAMES):
    root=dataset.resolve();out=output.resolve()
    protected=[root,Path('data/processed').resolve(),Path('data/experiment_v1').resolve(),Path('data/processed_partial').resolve()]
    if any(out==p or p in out.parents or out in p.parents for p in protected): raise ValueError('Sortie dans les donnees source')
    if out.exists() and any(out.iterdir()): raise ValueError('Sortie non vide')
    splits=json.loads(dates_path.read_text(encoding='utf8'))
    sources=[]
    for name in frames:
        if Path(name).name!=name or splits.get(name[:10])!='train': raise ValueError('Nom ou journee Train invalide')
        path=(root/'train'/name).resolve()
        if path.parent!=(root/'train').resolve() or not path.is_file(): raise ValueError(f'Image Train absente : {name}')
        sources.append(path)
    if len(set(sources))!=len(sources): raise ValueError('Images dupliquees')
    target=out/'train';target.mkdir(parents=True,exist_ok=True)
    for src in sources:
        with src.open('rb') as a, (target/src.name).open('xb') as b: shutil.copyfileobj(a,b)
    return len(sources)


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--date-splits',type=Path,default=Path('data/processed/date_splits.json'));p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    print(f'{export_frames(a.dataset,a.date_splits,a.output)} images Train sans annotations exportees.')

if __name__=='__main__':main()
