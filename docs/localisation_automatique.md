# Localisation fixe générée à partir d'une image Train

Cette procédure remplace le dessin manuel pour la configuration automatique. Elle construit des coordonnées **une seule fois** depuis les annotations COCO d'une image de référence Train, puis la démonstration utilise uniquement le JSON fixe et les images. Le fichier `configs/parking_final.json` existant n'est pas remplacé.

## Données et provenance vérifiées

La référence est `train/2012-10-12_06_57_32_jpg.rf.7a4964cda288c397ef66accc865df322.jpg`, ID image COCO 5426, dimensions réelles et COCO 640 × 640. Elle est dans le `train` Roboflow et la journée `2012-10-12` est aussi affectée à Train dans `data/processed/date_splits.json`. Les 100 annotations de cette image ont été sélectionnées parce que leur catégorie appartient à la hiérarchie COCO `spaces`, sans filtrage selon l'occupation ; leur catégorie n'est pas enregistrée dans la configuration. Le générateur refuse une catégorie annotée extérieure à cette hiérarchie plutôt que de l'écarter silencieusement.

La lecture du fichier COCO `train/_annotations.coco.json` est nécessaire à la génération ; parmi ses annotations, seules celles dont `image_id` correspond à la référence servent à construire les boîtes. La structure du fichier d'origine peut contenir d'autres journées, dont certaines affectées à Validation ou Test expérimental ; leurs annotations ne sont pas utilisées pour sélectionner, construire ou ajuster les coordonnées. Aucun fichier COCO `valid` ou `test` n'est ouvert. Pour la démonstration, seules les images du 12 octobre de 06:57:32, 10:27:41 et 18:03:01, ainsi que le JSON de configuration sont lus : aucun JSON ou label COCO des images démontrées n'est consulté.

Les boîtes `[x,y,w,h]` sont arrondies vers l'extérieur (plancher pour le début, plafond pour la fin), limitées à l'image et converties en rectangles du schéma `smartparking.localization`. Les boîtes invalides sont signalées et exclues. Les ID `P001` à `P100` sont affectés par ordre déterministe de position et de géométrie ; l'ID d'annotation sert seulement à départager des géométries identiques. Les IDs ne prétendent pas être des identifiants physiques officiels des places.

La configuration [parking_auto.json](../configs/parking_auto.json) contient **100 régions valides**, aucune boîte exclue et aucune limitation à l'image. Une vérification indépendante a retrouvé les mêmes 100 boîtes que dans la référence, et les 100 PNG de cette référence correspondent exactement aux crops reconstruits. Ce nombre correspond aux annotations de cette image, pas nécessairement à toutes les places physiques du parking.

## Contrôles et limites

[Rapport de construction](../artifacts/localization/auto_train/rapport_construction.json) : aucun rectangle à 5 px ou moins du bord ; marge minimale 21 px. Selon le seuil sévère choisi (IoU ≥ 0,5 ou intersection / plus petite surface ≥ 0,8), aucune paire suspecte. Un [second diagnostic](../artifacts/localization/auto_train/rapport_geometrie_detail.json) plus sensible indique 89 paires avec intersection non nulle, dont **16 paires à revoir** avec IoU ≥ 0,15 (28 régions distinctes). L'IoU maximale est 0,2202. Ces seuils sont des heuristiques : la perspective et les boîtes englobantes peuvent naturellement se chevaucher ; une alerte ne prouve pas un doublon. Les IDs concernés figurent dans le rapport. L'absence d'alerte ne prouve pas qu'une place est correcte.

Le contrôle ORB/RANSAC sur les trois images a retenu respectivement 3 272, 2 035 et 1 308 correspondances cohérentes. Le déplacement maximal estimé aux coins est de 0,000, 0,098 et 0,435 px respectivement ; les résidus médians sont de 0,000, 0,063 et 0,345 px. Pour la démonstration, le contrôle demande au moins 30 correspondances cohérentes, une proportion ≥ 0,35, un résidu médian ≤ 1,5 px et un déplacement maximal estimé aux coins ≤ 4 px. Ce contrôle compare les pixels, ne déplace aucune région et ne reconnaît pas l'identité de la caméra. Il peut échouer avec un changement de lumière ou valider à tort une scène similaire, et ne garantit pas la stabilité locale. Les trois images proviennent d'une seule journée ; un contrôle humain des régions, de leur couverture et d'autres conditions reste nécessaire.

## Fichiers générés

- [Configuration automatique](../configs/parking_auto.json) et [rapport de construction](../artifacts/localization/auto_train/rapport_construction.json).
- [Visualisation de la référence avec toutes les régions](../artifacts/localization/auto_train/demo_detaille/2012-10-12_06_57_32/contours.png), ainsi que des vues de 20 régions par page dans le même dossier.
- [Grille de la référence](../artifacts/localization/auto_train/demo_detaille/2012-10-12_06_57_32/grille.png), [grille 10:27](../artifacts/localization/auto_train/demo_detaille/2012-10-12_10_27_41/grille.png) et [grille 18:03](../artifacts/localization/auto_train/demo_detaille/2012-10-12_18_03_01/grille.png).
- Les trois dossiers contiennent chacun 100 vignettes PNG `P001.png` à `P100.png`, vérifiées en 96 × 96 ; le fichier [compatibilite.json](../artifacts/localization/auto_train/demo_detaille/compatibilite.json) donne les mesures.

Les images de contrôle montrent des boîtes et des IDs seulement : elles ne contiennent aucune prédiction d'occupation. Les régions sont dérivées d'annotations de référence et restent à examiner, notamment celles signalées par le diagnostic géométrique. Il ne faut pas utiliser les annotations de l'image traitée à l'inférence.

## Reproduire

Depuis PowerShell, les sorties doivent être nouvelles ou vides. La configuration de référence existe déjà : pour vérifier la reproduction sans l'écraser, utiliser un autre nom.

```powershell
Set-Location 'C:\Users\user\SmartParking'
$Dataset = 'C:\Users\user\Desktop\Semestre 9 Anfa\Vision Artificielle'
.\.venv\Scripts\python.exe -m smartparking.build_fixed_config --dataset $Dataset --config-out 'configs\parking_auto_reproduit_2.json' --report-out 'artifacts\localization\auto_train\rapport_reproduit_2.json'
Get-FileHash 'configs\parking_auto.json' -Algorithm SHA256
Get-FileHash 'configs\parking_auto_reproduit_2.json' -Algorithm SHA256
.\.venv\Scripts\python.exe -m smartparking.region_quality --config 'configs\parking_auto_reproduit_2.json' --output 'artifacts\localization\auto_train\geometrie_reproduite.json'
```

La démonstration utilise la configuration existante, ajoute automatiquement la référence et reçoit deux autres images :

```powershell
Set-Location 'C:\Users\user\SmartParking'
$Dataset = 'C:\Users\user\Desktop\Semestre 9 Anfa\Vision Artificielle'
$Image1 = Join-Path $Dataset 'train\2012-10-12_10_27_41_jpg.rf.5eb78ecb708b3b4886e9527dd8c6dbd3.jpg'
$Image2 = Join-Path $Dataset 'train\2012-10-12_18_03_01_jpg.rf.e21cbebcb9239e3648d35461af5b320f.jpg'
.\.venv\Scripts\python.exe -m smartparking.demo_fixed --dataset $Dataset --config 'configs\parking_auto.json' --images $Image1 $Image2 --output 'artifacts\localization\auto_train\demo_reproduction'
.\.venv\Scripts\python.exe -m pytest -q
```

Si la vérification de cadrage échoue, aucun crop n'est produit. Les erreurs de résolution, un angle différent, une caméra différente ou une variation de lumière peuvent la déclencher. Pour les futures caractéristiques d'Aya, le module fournit des images BGR `uint8` de 96 × 96 ; Malak pourra associer uniquement les classes fournies par son futur modèle via `attach_predictions`, comme décrit dans [localisation.md](localisation.md). Le système actuel n'implémente ni HOG, ni LBP, ni entraînement ou inférence SVM.

## Résultat de la suite

Après correction d'un nouveau test synthétique, la suite complète a été exécutée : **35 tests réussis en 45,41 s**. Le second fichier JSON généré pour vérification était identique à `parking_auto.json` par SHA-256. Ces tests ne constituent pas une validation humaine des régions physiques.

La CLI générale `smartparking.localization` contrôle les dimensions et peut vérifier un identifiant fourni par l'appelant, mais ne reconnaît pas la caméra. Utiliser une source de capture fiable et le contrôle de cadrage de `smartparking.demo_fixed` avant toute extraction opérationnelle ; ce contrôle reste heuristique.
