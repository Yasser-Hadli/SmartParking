# Soutenance : caméra UFPR04

## Périmètre et provenance

La configuration fixe contient **28 places annotées** dans les deux rangées centrales d'UFPR04. Des véhicules et des places peuvent être visibles ailleurs ; ils sont **hors du périmètre surveillé** et ne sont pas comptés. La vue PUCPR contient 100 régions annotées mais laisse de nombreuses zones visibles hors annotations ; UFPR05 contient 40 régions et laisse aussi de nombreux véhicules hors des contours. L'examen visuel des vues disponibles motive le choix d'une zone centrale plus lisible sur UFPR04, sans établir une couverture complète de toutes les places physiques.

Les contours proviennent d'une image Train du 14 décembre 2012, sans redessin manuel. Une partie de la caméra s'est déplacée en janvier : le contrôle de cadrage doit refuser ce nouveau cadrage. L'original V3 est conservé. Le modèle HOG/LBP/SVM V3 est chargé avec ses vérifications d'intégrité et son prétraitement d'origine ; la configuration et l'image de référence UFPR04 ont aussi des empreintes contrôlées. L'image analysée n'est jamais accompagnée de ses annotations pendant l'inférence.

Données : [PKLot, Almeida et al. (2015)](https://web.inf.ufpr.br/luizoliveira/research-interests/pklot/), CC BY 4.0 ; échantillons et annotations issus du [miroir Voxel51/PKLot](https://huggingface.co/datasets/Voxel51/PKLot). Les chemins des originaux, dates et labels utilisés hors inférence sont dans `annotations/ufpr04/selection_evaluation.json`.

## Évaluation

La géométrie des images évaluées correspond aux mêmes contours XML que la référence Train. Les dates de validation sont les 11, 15, 16 et 20 décembre ; celles de démonstration sont les 8, 17, 18, 21 et 22 décembre. Aucune date ne recoupe la date Train. Pour la validation, cinq niveaux d'occupation ont été ciblés par date lorsque disponibles. Les dix premières images de démonstration ont été choisies aux heures fixes les plus proches de 7 h 30 et 12 h ; cinq autres ont été ajoutées systématiquement à 15 h. Les résultats n'ont pas servi à exclure des images.

Le seuil V3 d'origine (−0,15) a été comparé sur les seules 19 images de validation acceptées. Un seuil de +0,15 a été choisi en maximisant le F1 macro ; avec validation croisée par date, le F1 macro agrégé passe de **0,911 à 0,954**. Le modèle lui-même n'a pas été réentraîné. Une image de validation sur 20 a été refusée par le cadrage.

| Évaluation | Images acceptées | Matrice : vrai libre / occupé × prédit libre / occupé | Exactitude des décisions | F1 macro |
|---|---:|---|---:|---:|
| Validation, seuil initial | 19/20 | `[[186, 45], [0, 298]]` | 91,49 % | 0,911 |
| Validation, seuil retenu sur ces données | 19/20 | `[[217, 14], [8, 290]]` | 95,84 % | 0,958 |
| Démonstration, dates distinctes | 13/15 | `[[170, 12], [2, 180]]` | 96,15 % | 0,962 |

La ligne de validation avec seuil retenu est optimiste puisque le seuil y a été choisi ; la validation croisée par date ci-dessus et les dates de démonstration séparées donnent un contrôle supplémentaire. Les métriques ne portent que sur les places étiquetées des images acceptées : les images refusées ne sont pas des classifications correctes et ne sont pas incluses dans ces taux. Les résultats de démonstration ne portent que sur 13 images acceptées et ne prouvent pas la généralisation à toutes les conditions. Les contours étant fixes pour cette sélection, la métrique de classification suppose ces contours ; elle ne mesure pas les places hors périmètre. Sur cette machine, le temps moyen mesuré sur les 13 images acceptées était d'environ 2,7 s par image, avec d'autres calculs en cours.

Les deux refus de démonstration proviennent de correspondances statiques insuffisantes ; ils restent dans la liste. Une image UFPR04 de janvier déplacée, une image UFPR05 et une image PUCPR ont également été refusées par le contrôle de cadrage. Les rapports et images se trouvent sous `artifacts/evaluation_ufpr04/`.

## Lancement et reproduction

Depuis la racine du projet :

```powershell
.\.venv\Scripts\python.exe -m smartparking.app_smartparking
```

L'accueil utilise UFPR04. Cliquer sur **DÉMARRER L'ANALYSE**, choisir une image et cliquer sur **ANALYSER**. Les modes V3, hybride et V1 restent disponibles. Les contours verts indiquent les places prédites libres, les rouges les places prédites occupées ; les compteurs ne concernent que les 28 régions configurées.

```powershell
# Si les images sélectionnées doivent être récupérées à nouveau :
.\.venv\Scripts\python.exe -m smartparking.telecharger_ufpr04
# Évaluation et tests ciblés :
.\.venv\Scripts\python.exe -m smartparking.evaluation_ufpr04 --split valid --baseline-v3
.\.venv\Scripts\python.exe -m smartparking.calibration_ufpr04
.\.venv\Scripts\python.exe -m smartparking.evaluation_ufpr04 --split valid
.\.venv\Scripts\python.exe -m smartparking.evaluation_ufpr04 --split demo
.\.venv\Scripts\python.exe -m pytest tests/test_pipeline_ufpr04.py tests/test_app_smartparking.py tests/test_pipeline_v3.py -q
```

`calibration_ufpr04` lit `valid_baseline.json`, enregistré avec le seuil V3 d'origine. Les annotations ne sont lues que par les scripts d'évaluation, séparément de l'inférence. Pour reconstruire la configuration depuis le fichier `samples.json` du miroir téléchargé :

```powershell
.\.venv\Scripts\python.exe -m smartparking.construction_ufpr04 --annotations-source artifacts/pklot_source/samples.json --sortie artifacts/pklot_source/parking_reconstruit_nouveau.json
```
