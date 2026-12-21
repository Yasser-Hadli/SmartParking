# Livraison SmartParking — partie Yasser

Ce document transmet la préparation des données et l'intégration de localisation. Aya réalise HOG/LBP ; Malak réalise l'entraînement et la reconnaissance SVM. Aucun de ces algorithmes n'est fourni par la partie Yasser.

## Architecture

```text
SmartParking/
├── smartparking/
│   ├── prepare.py                  # PKLot COCO -> vignettes et metadata
│   ├── experiment.py               # sélection expérimentale par split et date
│   ├── build_fixed_config.py        # configuration depuis une référence Train, une fois
│   ├── localization.py             # lecture des régions, extraction et interface des classes
│   ├── demo_fixed.py               # vérification de cadrage et démonstration sans COCO
│   ├── review_overlaps.py          # planche des paires à revoir
│   ├── review_train_days.py        # contrôle sur d'autres journées Train
│   ├── export_experiment.py        # export limité aux vignettes du manifeste
│   └── export_demo_images.py       # six images Train pour les contrôles
├── configs/parking_auto.json       # 100 rectangles fixes de la caméra de référence
├── data/processed/                 # données préparées, absentes de Git
├── data/experiment_v1/manifest.csv
├── docs/                           # protocole, limites et documents de transmission
├── tests/                          # pytest
└── requirements.txt                # dépendances vérifiées sous Python 3.11 Windows
```

Yasser a préparé et audité les images, regroupé les splits par journée, produit le manifeste expérimental et isolé la localisation par coordonnées fixes. La configuration est générée une fois à partir de l'image Train du 12 octobre 2012 ; aucune annotation de l'image courante n'est lue pendant le découpage. Les 100 régions proviennent de 100 boîtes annotées ; leur exhaustivité et leur identité physique ne sont pas garanties.

## Format des données pour Aya et Malak

Le manifeste est `data/experiment_v1/manifest.csv`. Les chemins `filepath` sont des chemins POSIX **relatifs au dossier qui contient le manifeste**, par exemple `../processed/train/libre/....jpg`. Ils ne contiennent pas `C:\\Users\\user`. Ils sont portables si l'arborescence `data/experiment_v1` et `data/processed` reste voisine, même sur un autre disque ou ordinateur. Les autres champs comprennent `label`, `split`, `capture_date`, `original_split`, `source_image_id`, `source_filename`, `annotation_id` et les coordonnées COCO d'origine. L'identité de source est le couple `(original_split, source_image_id)` car les IDs sont locaux au split Roboflow.

Les images sont des JPEG 96 × 96 pixels. OpenCV les lit ici en BGR `uint8`, forme `(96,96,3)`. Les labels du manifeste sont des entiers écrits en texte : **0 = Libre, 1 = Occupée**. Les ensembles sont fixés : Train 6 000 + 6 000, Validation 1 500 + 1 500, Test 1 500 + 1 500. Exemple de lecture portable :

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
            raise ValueError(f'Vignette invalide : {image_path}')
        label, split = int(row['label']), row['split']
        # Traiter avec les futures fonctions d'Aya en préservant split.
```

Ne pas utiliser les boîtes ou étiquettes COCO de l'image courante pour localiser les places à l'inférence. Les coordonnées du manifeste servent à la traçabilité. Le jeu est équilibré : ses fréquences ne représentent pas nécessairement l'occupation réelle.

## Interfaces à raccorder

**Aya** reçoit une liste ordonnée de `spot.image` renvoyée par `extract_spots` ; elle définira les conversions de couleur ou de niveaux de gris, les paramètres et l'ordre des caractéristiques HOG/LBP. Elle doit appliquer strictement les mêmes transformations qu'à l'entraînement. La variation entre les crops annotés d'entraînement et les régions fixes devra être évaluée.

**Malak** reçoit les vecteurs et les classes, entraîne son SVM et conserve avec lui le normaliseur ajusté sur Train uniquement. Validation sert à choisir les paramètres ; Test reste réservé au bilan final. Toute validation croisée doit respecter les groupes de dates et ajuster le normaliseur à l'intérieur du pli d'entraînement. Le pipeline sauvegardé doit exposer `predict` et retourner 0 ou 1 par place, sans introduire de prédictions fictives.

Le raccordement suivant est un **contrat**, à appeler seulement lorsque les fonctions et le modèle entraîné existent :

```python
from smartparking.demo_fixed import check_view
from smartparking.localization import extract_spots, attach_predictions

def reconnaitre(image_bgr, reference_bgr, camera_id_verifie, config,
                extraire_features, pipeline_entraine):
    check_view(reference_bgr, image_bgr)  # vérification heuristique, pas identification caméra
    places = extract_spots(image_bgr, config, camera_id=camera_id_verifie)
    vecteurs = extraire_features([place.image for place in places])
    classes = pipeline_entraine.predict(vecteurs)
    if len(classes) != len(places):
        raise ValueError('Une classe est requise par place')
    return attach_predictions(places, {p.id: c for p, c in zip(places, classes)})
```

`extract_spots` retourne des objets contenant `id`, `image` et `bbox` `(x1,y1,x2,y2)` à fin exclusive. `attach_predictions` valide les IDs et associe les classes fournies, sans modèle ni score. `camera_id_verifie` doit venir d'une source de capture fiable : sa chaîne et la résolution ne suffisent pas à identifier une caméra. La référence en image est fournie séparément des vignettes expérimentales.

## Derniers contrôles et blocages

La [planche numérotée](figures/planche_recouvrements.png) et le [tableau IoU](figures/tableau_iou.csv) présentent les 16 paires signalées, soit 28 régions distinctes. Jaune et magenta représentent les deux rectangles de chaque paire ; les IoU vont de 0,154 à 0,220. Ces recouvrements et la présence de contexte dans certaines boîtes doivent être examinés ; aucune région n'est déclarée validée humainement.

Le contrôle d'image seul donne les résultats suivants pour cinq journées Train différentes de celle de référence ; les noms complets sont dans [journees_train.csv](figures/journees_train.csv). Aucun label ou annotation COCO de ces images n'a été lu pour le contrôle.

| Date Train | Résultat | Points cohérents | Déplacement max. estimé aux coins |
|---|---|---:|---:|
| 12 septembre 2012 | accepté | 332 | 2,03 px |
| 13 octobre 2012 | accepté | 1 371 | 0,87 px |
| 31 octobre 2012 | accepté | 505 | 2,63 px |
| 14 septembre 2012 | rejeté : correspondances insuffisantes | — | — |
| 11 octobre 2012 | rejeté : correspondances insuffisantes | — | — |

Les deux images rejetées semblent montrer le même point de vue avec davantage de véhicules, mais seules 20 et 23 correspondances passent le filtre ORB, sous le seuil de 30. Le rejet ne démontre pas une autre caméra. **Blocage de démonstration :** la vérification actuelle peut refuser un cadrage utilisable quand la scène change. Évaluer son taux de rejet et une méthode plus robuste sur des données appropriées avant de la considérer fiable ; ne pas simplement baisser les seuils sur les images Test. Même accepté, le contrôle est heuristique et ne valide pas automatiquement les 100 régions.

Une comparaison géométrique COCO antérieure a consulté les boîtes, sans les classes, d'images dont les dates appartiennent notamment à Validation et Test expérimentaux. Ne pas régler les régions ou choisir le modèle sur ces résultats Test ; prévoir des données supplémentaires non consultées pour une évaluation finale strictement indépendante. Une anomalie possible d'étiquette source a aussi été signalée dans [experiment_v1.md](experiment_v1.md).

## Préparer le partage

Le code, les tests, les documents et `configs/parking_auto.json` se transmettent par Git ; `.gitignore` exclut notamment les données, les sorties `artifacts`, les environnements virtuels, les archives et `livraison_equipe`. Vérifier l'état avant tout ajout ; aucune publication ni aucun commit n'est effectué automatiquement :

```powershell
Set-Location 'C:\Users\user\SmartParking'
git status --short
git add -- .gitignore README.md requirements.txt pytest.ini smartparking tests docs configs/parking_auto.json
git status --short
```

Un dossier **séparé de Git** `livraison_equipe` a été préparé avec exactement les 18 000 JPEG référencés, un `metadata.csv` réduit à ces vignettes, `date_splits.json`, le manifeste inchangé et six images Train sans annotations pour les démonstrations. Il ne contient pas les 711 856 vignettes. Le volume des JPEG expérimentaux est de 44 539 441 octets ; le manifeste a été comparé à l'original et 100 JPEG échantillonnés correspondent par SHA-256. La copie ne modifie pas les données sources.

Pour reconstruire ce dossier dans un autre emplacement vide sur le poste de Yasser :

```powershell
Set-Location 'C:\Users\user\SmartParking'
$Dataset = 'C:\Users\user\Desktop\Semestre 9 Anfa\Vision Artificielle'
.\.venv\Scripts\python.exe -m smartparking.export_experiment --manifest 'data\experiment_v1\manifest.csv' --output 'livraison_equipe_reproduction' --dry-run
.\.venv\Scripts\python.exe -m smartparking.export_experiment --manifest 'data\experiment_v1\manifest.csv' --output 'livraison_equipe_reproduction'
.\.venv\Scripts\python.exe -m smartparking.export_demo_images --dataset $Dataset --output 'livraison_equipe_reproduction\demo_images'
```

Chaque commande d'export refuse d'écraser un dossier non vide. Si une copie est interrompue, reprendre dans un nouveau dossier vide. `metadata.csv` de la livraison est un **sous-ensemble de 18 000 lignes**, pas le fichier complet des 711 856 annotations ; pour régénérer le jeu expérimental ou toute la préparation, il faut à nouveau le dataset PKLot d'origine et ses JSON.

Pour archiver le dossier préparé et le transmettre par le canal choisi par l'équipe :

```powershell
Set-Location 'C:\Users\user\SmartParking\livraison_equipe'
..\.venv\Scripts\python.exe -m zipfile -c '..\livraison_equipe_donnees.zip' data demo_images
..\.venv\Scripts\python.exe -m zipfile -t '..\livraison_equipe_donnees.zip'
```

Choisir un autre nom si l'archive existe déjà. Sur un poste Windows d'Aya ou Malak, cloner le dépôt dans un dossier de son choix, puis depuis ce dossier **sans `data` préexistant**, extraire les deux dossiers de l'archive et créer un environnement Python 3.11 :

```powershell
Set-Location 'D:\MesProjets\SmartParking' # exemple : adapter au dossier du clone
Expand-Archive -LiteralPath 'D:\Transfert\livraison_equipe_donnees.zip' -DestinationPath '.'
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Les versions des dépendances sont celles observées dans l'environnement Windows actuel ; l'installation nécessite leur disponibilité pour la plateforme du destinataire. Les six images `demo_images/train` permettent de reproduire les contrôles sans copier de JSON COCO. Les sorties `artifacts` sont exclues de Git et peuvent être régénérées ; la planche et les tableaux compacts dans `docs/figures` sont transmis avec le code.

### Commandes pour les contrôles locaux

Les commandes suivantes utilisent les six images fournies. Chaque dossier de sortie doit être nouveau ou vide :

```powershell
Set-Location 'D:\MesProjets\SmartParking' # adapter au dossier du clone
$D = (Resolve-Path 'demo_images').Path
$Ref = Join-Path $D 'train\2012-10-12_06_57_32_jpg.rf.7a4964cda288c397ef66accc865df322.jpg'
.\.venv\Scripts\python.exe -m smartparking.review_overlaps --config 'configs\parking_auto.json' --image $Ref --output 'artifacts\review_recouvrements'
$I1 = Join-Path $D 'train\2012-09-12_06_05_16_jpg.rf.aa059af912ba1103c6fd330f06b04e3d.jpg'
$I2 = Join-Path $D 'train\2012-10-13_07_03_36_jpg.rf.6fe192258cf5caa5a3b45feff15cc183.jpg'
$I3 = Join-Path $D 'train\2012-10-31_06_22_58_jpg.rf.2821758721554c7f2d8166f5e44203b0.jpg'
$I4 = Join-Path $D 'train\2012-09-14_13_21_22_jpg.rf.709b39265544413ef6f3510062c606dd.jpg'
$I5 = Join-Path $D 'train\2012-10-11_13_36_46_jpg.rf.eae960af261bb0c1758cfd144d1d8682.jpg'
.\.venv\Scripts\python.exe -m smartparking.review_train_days --dataset $D --config 'configs\parking_auto.json' --images $I1 $I2 $I3 $I4 $I5 --output 'artifacts\review_journees'
.\.venv\Scripts\python.exe -m smartparking.demo_fixed --dataset $D --config 'configs\parking_auto.json' --images $I1 $I2 $I3 --output 'artifacts\demo_train'
```

`review_train_days` sauvegarde aussi des contours de diagnostic pour les images rejetées, clairement marqués comme tels ; aucune classe n'est prédite. `demo_fixed` arrête la démonstration si un contrôle échoue. Les contours et les vignettes ne valident pas les régions automatiquement.

## Vérifications effectuées pour cette livraison

La suite complète a réussi : **44 tests pytest**. Depuis le dossier portable déplacé, les six tests du manifeste ont également réussi, y compris la lecture des 18 000 vignettes et la comparaison avec le `metadata.csv` réduit. Une reproduction des contrôles sur les six images livrées a retrouvé trois journées acceptées et deux rejetées ; la démonstration sur la référence et les trois journées acceptées a produit 100 vignettes par image sans lire de JSON COCO.

L'archive `livraison_equipe_donnees.zip` a été créée et contrôlée avec `python -m zipfile -t`. Son inventaire contient 18 000 JPEG de vignettes et six images Train de démonstration. Le contrôle d'intégrité ZIP ne remplace pas une vérification après transmission ; le destinataire peut relancer `python -m zipfile -t` sur l'archive reçue.

Empreinte SHA-256 de l'archive créée pour cette livraison : `8e5ca0d7d13c3c9cbb651429878daec88826ae6455e24d56d751ae58cf7656a9`. Après transfert, la comparer avec `Get-FileHash -Algorithm SHA256` sur le fichier reçu.
