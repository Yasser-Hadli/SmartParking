"""Export only manifest-referenced crops into a portable directory tree."""
import argparse
import collections
import csv
from pathlib import Path, PurePosixPath
import shutil


def inspect_manifest(manifest, expected=18000):
    manifest=manifest.resolve(); source_root=(manifest.parent.parent/'processed').resolve()
    if not manifest.is_file() or not source_root.is_dir(): raise ValueError('Manifest ou dossier processed introuvable')
    counts=collections.Counter(); records=[]; seen=set(); total_bytes=0
    with manifest.open(encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f)
        if not {'filepath','label','split'}.issubset(reader.fieldnames or []): raise ValueError('Champs manquants dans le manifest')
        for row in reader:
            # Manifest paths are portable POSIX relative paths, exactly ../processed/<split>/<class>/<file>.
            raw=row['filepath']; p=PurePosixPath(raw)
            if '\\' in raw or p.is_absolute() or len(p.parts)!=5 or p.parts[:2]!=('..','processed') or any(x in ('.','..') for x in p.parts[2:]): raise ValueError(f'Chemin non portable : {raw}')
            split,label=row['split'],row['label']; class_dir={'0':'libre','1':'occupee'}.get(label)
            if split not in ('train','valid','test') or class_dir is None or p.parts[2]!=split or p.parts[3]!=class_dir: raise ValueError(f'Label ou split incoherent : {raw}')
            rel=Path(*p.parts[2:]);source=(source_root/rel).resolve()
            if source_root not in source.parents or not source.is_file(): raise ValueError(f'Vignette introuvable ou hors dossier : {raw}')
            if rel in seen: raise ValueError(f'Vignette dupliquee : {raw}')
            seen.add(rel);records.append((source,rel));counts[(split,label)]+=1;total_bytes+=source.stat().st_size
    if expected is not None and len(records)!=expected: raise ValueError(f'Nombre inattendu : {len(records)} au lieu de {expected}')
    return manifest,source_root,records,counts,total_bytes


def copy_metadata_subset(source_root, output, records):
    """Keep only metadata for exported crops, so manifest checks remain portable."""
    metadata=source_root/'metadata.csv'
    if not metadata.is_file():
        return False
    wanted={rel.as_posix() for _,rel in records}; seen=set();target=output/'data'/'processed'/'metadata.csv'
    target.parent.mkdir(parents=True,exist_ok=True)
    with metadata.open(encoding='utf-8',newline='') as src, target.open('x',encoding='utf-8',newline='') as dst:
        reader=csv.DictReader(src)
        if not reader.fieldnames or 'filepath' not in reader.fieldnames: raise ValueError('metadata.csv invalide')
        writer=csv.DictWriter(dst,fieldnames=reader.fieldnames);writer.writeheader()
        for row in reader:
            key=row['filepath']
            if key in wanted:
                if key in seen: raise ValueError('Chemin duplique dans metadata.csv')
                writer.writerow(row);seen.add(key)
    if seen!=wanted: raise ValueError(f'Metadonnees manquantes : {len(wanted-seen)}')
    return True


def export(manifest,output,*,expected=18000,dry_run=False):
    manifest,source_root,records,counts,total_bytes=inspect_manifest(manifest,expected)
    target=output.resolve(); protected=(manifest.parent,source_root,Path('data/processed_partial').resolve())
    if any(target==p or p in target.parents or target in p.parents for p in protected): raise ValueError('Destination chevauchant les donnees source')
    if target.exists() and any(target.iterdir()): raise ValueError('Destination non vide')
    report={'images':len(records),'bytes':total_bytes,'counts':{s:{l:counts[(s,l)] for l in ('0','1')} for s in ('train','valid','test')},'dry_run':dry_run}
    if dry_run: return report
    target.mkdir(parents=True,exist_ok=True)
    for source,rel in records:
        dest=target/'data'/'processed'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        # Exclusive create: never overwrite a pre-existing destination file.
        with source.open('rb') as src, dest.open('xb') as dst: shutil.copyfileobj(src,dst,1024*1024)
    out_manifest=target/'data'/'experiment_v1'/'manifest.csv';out_manifest.parent.mkdir(parents=True,exist_ok=True)
    with manifest.open('rb') as src, out_manifest.open('xb') as dst: shutil.copyfileobj(src,dst)
    report['metadata_subset']=copy_metadata_subset(source_root,target,records)
    date_splits=source_root/'date_splits.json'
    if date_splits.is_file():
        with date_splits.open('rb') as src, (target/'data'/'processed'/'date_splits.json').open('xb') as dst: shutil.copyfileobj(src,dst)
    return report


def main():
    import json
    p=argparse.ArgumentParser(description='Exporter uniquement les vignettes referencees par le manifest.')
    p.add_argument('--manifest',type=Path,default=Path('data/experiment_v1/manifest.csv'));p.add_argument('--output',type=Path,required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    print(json.dumps(export(a.manifest,a.output,dry_run=a.dry_run),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
