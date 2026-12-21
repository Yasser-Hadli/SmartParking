"""Export a small code/documentation archive without data or environments."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def export_code(project, output):
    project=project.resolve();out=output.resolve()
    protected=[project/'data'/'processed',project/'data'/'experiment_v1',project/'data'/'processed_partial']
    if any(out==p or p in out.parents for p in protected): raise ValueError('Archive dans des donnees protegees')
    if out.exists(): raise FileExistsError(f'Archive existante : {out}')
    required=['.gitignore','README.md','requirements.txt','pytest.ini','configs/parking_auto.json']
    files=[project/x for x in required]
    for directory,patterns in [('smartparking',('*.py',)),('tests',('test_*.py',)),('docs',('*.md',)),('docs/figures',('*.png','*.csv'))]:
        for pattern in patterns: files.extend(sorted((project/directory).glob(pattern)))
    if any(not f.is_file() for f in files): raise ValueError('Fichier de livraison requis manquant')
    if not (project/'smartparking'/'localization.py') in files or not (project/'tests'/'test_experiment.py') in files: raise ValueError('Code ou tests manquants')
    out.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(out,'x',compression=ZIP_DEFLATED) as z:
        for f in sorted(set(files)):
            resolved=f.resolve()
            if project not in resolved.parents: raise ValueError('Fichier hors projet')
            z.write(resolved,resolved.relative_to(project).as_posix())
    return len(set(files))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    print(f'{export_code(Path(__file__).resolve().parents[1],a.output)} fichiers de code et documentation exportes ; aucune donnee experimentale.')

if __name__=='__main__':main()
