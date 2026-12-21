# SmartParking — jeu expérimental v1 et audit qualité

## Reproduire avec PowerShell

Depuis `C:\Users\user\SmartParking`, avec `.venv` et le dataset PKLot original accessible :

```powershell
Set-Location 'C:\Users\user\SmartParking'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m smartparking.experiment --dataset 'C:\Users\user\Desktop\Semestre 9 Anfa\Vision Artificielle' --processed 'data\processed' --output 'data\experiment_v1_reproduction_2'
Get-FileHash 'data\experiment_v1\manifest.csv' -Algorithm SHA256
Get-FileHash 'data\experiment_v1_reproduction_2\manifest.csv' -Algorithm SHA256
```

La sortie doit être vide et distincte de `data/processed` et du dataset original. Le chemin `data/experiment_v1` est déjà occupé ; employer un nouveau dossier pour ne rien écraser. La comparaison des empreintes du manifeste suppose les mêmes fichiers d'entrée et le même environnement Python/pandas. Les chemins du manifeste sont relatifs au dossier qui contient ce manifeste : il faut préserver la disposition où `experiment_v1` et `processed` sont deux sous-dossiers de `data`. Il ne faut ni recopier ni déplacer les vignettes pour utiliser le manifeste.

La graine de sélection est `20261220`. Pour chaque split et classe, le script alterne les dates, puis les images source au sein de chaque journée ; les choix dans une image sont mélangés avec cette graine. Si une journée est peu fournie, une image peut être réutilisée. Les classes sont échantillonnées séparément et une même image peut contribuer aux deux classes dans son propre split. Le script contrôle au préalable la présence des classes, l'unicité des chemins ainsi que la séparation des dates et des images source.

## Pour Aya : entrée HOG et LBP

`data/experiment_v1/manifest.csv` contient une ligne par vignette, avec `filepath`, `label`, `split`, `capture_date`, `original_split`, `source_image_id`, `source_filename`, `annotation_id` et les coordonnées COCO. `filepath` est un chemin relatif au répertoire du manifeste, et non au répertoire courant ; il pointe vers `data/processed`. `label` vaut **0 pour Libre et 1 pour Occupée**. `split` vaut `train`, `valid` ou `test` et doit être conservé. Les ID COCO sont locaux au split d'origine : utiliser le couple `(original_split, source_image_id)` pour identifier l'image source.

Exemple de lecture, sans extraction de caractéristiques :

```python
from pathlib import Path
import csv
import cv2

manifest = Path('data/experiment_v1/manifest.csv').resolve()
with manifest.open(encoding='utf-8', newline='') as f:
    for row in csv.DictReader(f):
        image_path = (manifest.parent / row['filepath']).resolve()
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None or image.shape != (96, 96, 3):
            raise ValueError(f'Image invalide : {image_path}')
        label = int(row['label'])
        split = row['split']
        # Convertir selon le format documenté des futures fonctions HOG/LBP.
```

OpenCV fournit ici des images couleur BGR de 96 × 96 pixels, de type `uint8`. Pour HOG et LBP, Aya devra documenter toute conversion en niveaux de gris et les paramètres choisis ; appliquer les mêmes transformations aux trois splits sans les mélanger. Les coordonnées COCO sont conservées pour la traçabilité et le contrôle, pas comme entrée d'inférence.

## Pour Malak : protocole d'évaluation

1. Extraire les caractéristiques avec des choix identiques pour tous les splits. Ajuster tout traitement qui apprend des paramètres sur Train seulement ; en particulier, ajuster le normaliseur sur les caractéristiques Train, puis transformer Validation et Test avec ce même normaliseur.
2. Entraîner les modèles candidats sur Train. Utiliser Validation pour choisir les paramètres, les transformations et le modèle. Pour une validation croisée interne à Train, regrouper par date et ajuster le normaliseur séparément dans chaque pli d'entraînement.
3. Geler les choix et évaluer Test une seule fois pour le bilan final ; ne pas choisir de paramètres à partir du résultat Test. Si un réentraînement Train + Validation est décidé après sélection, l'annoncer et ajuster à nouveau le normaliseur uniquement sur cette nouvelle partie d'entraînement, avant l'évaluation finale Test.

Les deux classes sont équilibrées par construction : 6 000 par classe en Train et 1 500 par classe dans chacun de Validation et Test. Ce choix facilite la comparaison mais modifie les proportions naturelles d'occupation : interpréter précision et taux d'erreur en conséquence.

## Audit et limites

`rapport.json` contient les effectifs, le nombre de journées et d'images distinctes, ainsi que les résultats de l'audit. `audit_echantillon.csv` utilise des chemins relatifs ? `data/processed` et retrace 300 vignettes sélectionnées de manière reproductible dans le jeu expérimental : 50 par classe et par split, graine `20261221`. Le contrôle compare chaque étiquette, ID, nom de fichier, date et boîte au JSON COCO, lit l'image source et la vignette, reconstruit le crop puis son JPEG et compare les pixels décodés. Les 12 planches `planche_<split>_<label>_<numéro>.jpg` servent à la revue humaine : `0` signifie libre et `1` occupée. Un résultat `OK` signifie cohérence avec les données COCO, pas validation de la justesse réelle de l'annotation.

Une anomalie possible est visible dans `exemple_annotation_a_verifier.jpg` : la boîte COCO `original_split=valid`, `source_image_id=77`, `annotation_id=4843` est étiquetée libre alors qu'elle semble entourer un véhicule. Cette observation nécessite une revue humaine ; aucune étiquette source n'a été corrigée automatiquement.

Le fichier `similarites_sources_phash.csv` recense les paires de l'échantillon de sources situées dans des splits différents dont la distance de Hamming des pHash est au plus 8 sur 63 bits. Les huit premières paires sont illustrées dans `similarite_phash_*.jpg`. C'est un signal heuristique non calibré : les images d'une caméra fixe peuvent avoir un pHash proche malgré des voitures et dates différentes ; inversement le pHash peut manquer des images recadrées ou transformées. Les comparaisons concernent les 292 sources distinctes des 300 vignettes auditées, pas tous les fichiers du dataset ni tous les couples. Elles ne permettent pas d'estimer le taux global de doublons. Une première paire montre un même point de vue à des dates différentes : le regroupement par date n'élimine pas la corrélation de scène. Les sites et caméras n'étant pas identifiés de manière fiable, aucun test de généralisation à un nouveau site ou une nouvelle caméra ne peut être revendiqué.
