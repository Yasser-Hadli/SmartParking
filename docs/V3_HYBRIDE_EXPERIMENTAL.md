# V3 hybride expérimental

Le mode « V3 hybride » ajoute YOLOX-Nano à la V3 figée. L'analyse V3 conserve son modèle HOG/LBP/SVM et ses contrôles de format, qualité et cadrage. Le détecteur fonctionne sur CPU, sur l'image recalée entière et des tuiles chevauchantes ; les boîtes sont dédupliquées. Un véhicule associé à une place prédite libre par le SVM produit une incertitude, jamais une occupation imposée. Les cadres magenta signalent les détections non associées, ambiguës ou situées sur une région non analysée : ils peuvent inclure des véhicules sur des places existantes et des faux positifs.

La configuration `configs/parking_v3_hybride_experimental.json` conserve les 256 géométries d'origine et matérialise les désactivations gelées. Ce n'est pas une correction géométrique : aucune région n'a été activée faute de validation indépendante. Le chargeur vérifie d'abord le gel V3 et refuse les changements de géométrie ou de fiabilité dans cette configuration expérimentale.

## Démarrage

Depuis la racine du projet, après installation des dépendances du projet dans `.venv` :

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\installer_detecteur_v3.ps1
.\.venv\Scripts\python.exe -m smartparking.app_smartparking
```

Dans l'application, choisir une image, puis **V3 HYBRIDE** et **ANALYSER**. La case « Alertes véhicules » masque ou affiche la couche magenta. Pour comparer à l'original, choisir **V3**, lancer son analyse, puis basculer entre les deux résultats conservés pour l'image courante. L'enregistrement hybride comprend l'image et un JSON de détections. Un défaut de poids est signalé à l'analyse hybride et n'empêche pas d'utiliser V3.

```powershell
$images = Get-ChildItem .\demo_images\v3 -Filter '*.jpg' | Where-Object { $_.Name -match '^0[1-5]_' }
.\.venv\Scripts\python.exe -m smartparking.evaluation_hybride --sortie artifacts/evaluation_v3 $images.FullName
.\.venv\Scripts\python.exe -m pytest -q
```

Les images côte à côte et `comparaison.json` contiennent les prédictions, changements d'état, détections et temps. Ce sont des observations, pas des mesures de précision ou de rappel. Les cinq images proviennent de dates de validation et ne constituent pas une évaluation indépendante finale. Les annotations indépendantes complètes des places et véhicules de ces images ne sont pas présentes dans ce dossier : les faux positifs, faux négatifs, IoU, couverture et F1 ne peuvent donc pas être mesurés ici. Les métriques historiques de V3 ne doivent pas être attribuées au mode hybride.

Sur l'exécution enregistrée, les nombres de détections sont respectivement **0, 25, 45, 42 et 3** pour les images 01 à 05. Parmi elles, **0, 11, 29, 33 et 3** sont non associées, ambiguës ou sur une région non analysée. Aucune des cinq images ne produit de changement d'état de place ; chacune conserve 50 régions non analysées. Sur l'image chargée, des voitures à gauche reçoivent des cadres supplémentaires, mais certaines boîtes non associées sont en fait à l'intérieur du parking et quelques boîtes sont imprécises. Ces nombres ne sont donc pas des nombres de places manquantes ni de véritables positifs. Les durées de l'exécution figurent dans le JSON ; d'autres tests étaient exécutés en parallèle, elles ne constituent pas une mesure de référence contrôlée.

## Provenance et limites

Poids officiels [YOLOX-Nano ONNX](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx), SHA-256 `c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d`, téléchargés séparément car les fichiers ONNX sont exclus par `.gitignore`. Le [code YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) est sous Apache 2.0 ; les conditions précises de redistribution des poids préentraînés doivent être vérifiées auprès du fournisseur. Les performances sur les petites voitures et les associations restent insuffisamment validées. Aucun résultat de détection ne confirme qu'un véhicule est garé et aucune place libre supplémentaire n'est créée.
