# Classification libre / occupée : résultats (partie Malak)

Pipeline `StandardScaler` → `LinearSVC` sur les descripteurs HOG / LBP de `smartparking/features.py`, avec le contrat d'entrée inchangé. Tous les chiffres viennent de [`models/model_info.json`](../models/model_info.json), produit par `smartparking/classifier.py`.

## 1. Données, environnement et reproduction

| Élément | Valeur |
|---|---|
| Manifeste | `data/experiment_v1/manifest.csv` (non modifié) |
| Splits | **train = 12 000**, **valid = 3 000**, **test = 3 000**, classes équilibrées 50 / 50 (`0` libre, `1` occupée) |
| Journées | 80 en Train, 9 en Validation, 9 en Test |
| Contrôle de fuite | 0 date commune et 0 image source commune entre les splits, l'image source étant identifiée par `(original_split, source_image_id)`* |
| Dimensions | `hog` 4 356, `lbp` 10, `hog_lbp` 4 366 (float32, valeurs finies, labels dans {0, 1}, alignement X / y / indices vérifié) |
| Graine | `random_state = 20261225` ; `max_iter = 20000` |
| Gel du modèle | 2026-12-25T17:01:24Z (UTC) ; évaluation Test : 2026-12-25T17:02:38Z |
| Versions | Python 3.11.5, NumPy 2.4.6, OpenCV 5.1.0, scikit-image 0.26.0, scikit-learn 1.9.1, joblib 1.6.0 |

\* Les identifiants COCO sont locaux au split Roboflow d'origine. Un même `source_image_id` brut apparaît donc dans plusieurs splits (424 entre Train et Validation, 456 entre Train et Test, 101 entre Validation et Test) **sans désigner la même image**. Ces nombres sont rapportés à titre informatif.

```powershell
# 1) Sélection sur Validation et gel (Test non lu)
.\.venv\Scripts\python.exe -m smartparking.classifier --models models --figures docs/figures --sans-test
# 2) Évaluation unique sur Test du modèle gelé (refusée si elle a déjà eu lieu)
.\.venv\Scripts\python.exe -m smartparking.classifier --models models --figures docs/figures --test-seulement
```

**Garde-fous de procédure.**
- Le pipeline gelé est écrit sur disque, avec son empreinte SHA-256, **avant** toute lecture de Test.
- L'évaluation Test recharge ce fichier et vérifie l'empreinte.
- Une seconde évaluation est refusée dès que `model_info.json` contient déjà des métriques Test.
- Le normaliseur est une étape du `Pipeline` : il n'est ajusté que par `fit` sur Train, y compris dans chaque pli de validation croisée.

## 2. Comparaison sur Validation

Baseline `DummyClassifier(strategy="most_frequent")`, ajustée sur Train et évaluée sur Validation : accuracy **50,00 %**, F1 macro **33,33 %**. Elle prédit « libre » partout, soit la matrice `[[1500, 0], [1500, 0]]`.

Meilleur C par mode :

| Mode | Dim. | Meilleur C | Accuracy (%) | F1 macro (%) | Matrice `[[TN, FP], [FN, TP]]` | C en borne |
|---|---:|---:|---:|---:|---|:---:|
| baseline | — | — | 50,00 | 33,33 | `[[1500, 0], [1500, 0]]` | — |
| `hog` | 4356 | 1e-5 | 96,67 | 96,66 | `[[1492, 8], [92, 1408]]` | non |
| `lbp` | 10 | 1e-2 | 86,97 | 86,96 | `[[1325, 175], [216, 1284]]` | non |
| **`hog_lbp`** | 4366 | **1e-5** | **96,80** | **96,80** | `[[1492, 8], [88, 1412]]` | non |

![Accuracy et F1 macro sur Validation en fonction de C, par mode](figures/validation_svm_modes.png)

Les courbes `hog` (bleu) et `hog_lbp` (vert) sont presque superposées sur toute la grille.

<details>
<summary>Grille complète : 3 modes × 9 valeurs de C</summary>

Entraînement mesuré sur Train (12 000 exemples). L'inférence (ms/img) mesure le SVM seul sur des descripteurs déjà extraits : minimum de 5 passes après chauffe.

| Mode | Dim. | C | Accuracy (%) | F1 macro (%) | Précision 1 (%) | Rappel 1 (%) | n_iter | Converge | Entraînement (s) | Inférence (ms/img) |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| hog | 4356 | 1e-07 | 93,67 | 93,65 | 98,81 | 88,40 | 3 | oui | 3,1 | 0,0232 |
| hog | 4356 | 1e-06 | 95,00 | 94,99 | 99,34 | 90,60 | 4 | oui | 3,4 | 0,0234 |
| hog | 4356 | 1e-05 | 96,67 | 96,66 | 99,44 | 93,87 | 5 | oui | 9,9 | 0,0294 |
| hog | 4356 | 1e-04 | 96,07 | 96,06 | 99,08 | 93,00 | 6 | oui | 7,7 | 0,0246 |
| hog | 4356 | 1e-03 | 94,37 | 94,36 | 98,19 | 90,40 | 8 | oui | 7,5 | 0,0243 |
| hog | 4356 | 0,01 | 92,60 | 92,58 | 97,33 | 87,60 | 14 | oui | 10,3 | 0,0236 |
| hog | 4356 | 0,1 | 92,07 | 92,05 | 96,81 | 87,00 | 31 | oui | 14,5 | 0,0229 |
| hog | 4356 | 1 | 92,10 | 92,08 | 96,74 | 87,13 | 23 | oui | 11,5 | 0,0231 |
| hog | 4356 | 10 | 92,07 | 92,05 | 96,74 | 87,07 | 25 | oui | 10,9 | 0,0246 |
| lbp | 10 | 1e-07 | 72,47 | 72,47 | 72,47 | 72,47 | 2 | oui | 0,0 | 0,0002 |
| lbp | 10 | 1e-06 | 73,37 | 73,36 | 72,95 | 74,27 | 4 | oui | 0,0 | 0,0002 |
| lbp | 10 | 1e-05 | 78,57 | 78,54 | 76,66 | 82,13 | 3 | oui | 0,0 | 0,0002 |
| lbp | 10 | 1e-04 | 86,27 | 86,27 | 86,46 | 86,00 | 4 | oui | 0,0 | 0,0002 |
| lbp | 10 | 1e-03 | 86,93 | 86,93 | 87,89 | 85,67 | 4 | oui | 0,0 | 0,0002 |
| lbp | 10 | 0,01 | 86,97 | 86,96 | 88,01 | 85,60 | 5 | oui | 0,0 | 0,0002 |
| lbp | 10 | 0,1 | 86,90 | 86,90 | 88,04 | 85,40 | 5 | oui | 0,0 | 0,0002 |
| lbp | 10 | 1 | 86,83 | 86,83 | 87,97 | 85,33 | 5 | oui | 0,0 | 0,0002 |
| lbp | 10 | 10 | 86,80 | 86,80 | 87,91 | 85,33 | 5 | oui | 0,0 | 0,0002 |
| hog_lbp | 4366 | 1e-07 | 93,70 | 93,68 | 98,81 | 88,47 | 3 | oui | 2,5 | 0,0246 |
| hog_lbp | 4366 | 1e-06 | 95,17 | 95,16 | 99,42 | 90,87 | 4 | oui | 3,4 | 0,0234 |
| **hog_lbp** | 4366 | **1e-05** | **96,80** | **96,80** | 99,44 | 94,13 | 5 | oui | 4,6 | 0,0230 |
| hog_lbp | 4366 | 1e-04 | 96,33 | 96,33 | 99,15 | 93,47 | 6 | oui | 6,5 | 0,0231 |
| hog_lbp | 4366 | 1e-03 | 94,37 | 94,36 | 98,19 | 90,40 | 8 | oui | 7,0 | 0,0230 |
| hog_lbp | 4366 | 0,01 | 92,40 | 92,38 | 97,39 | 87,13 | 15 | oui | 11,5 | 0,0230 |
| hog_lbp | 4366 | 0,1 | 92,03 | 92,01 | 97,16 | 86,60 | 28 | oui | 14,3 | 0,0228 |
| hog_lbp | 4366 | 1 | 91,97 | 91,94 | 97,01 | 86,60 | 21 | oui | 10,5 | 0,0229 |
| hog_lbp | 4366 | 10 | 92,13 | 92,11 | 96,95 | 87,00 | 23 | oui | 10,9 | 0,0234 |

</details>

**Convergence.** Les 27 entraînements ont convergé : `n_iter` entre 2 et 31, très loin de `max_iter = 20000`, et **aucun `ConvergenceWarning`**. Les valeurs 0,01 / 0,1 / 1 / 10 du polycope sont **trop peu régularisées** pour des vecteurs de plus de 4 000 dimensions : C trop grand, donc sur-apprentissage, et environ 92 % d'accuracy pour HOG. L'optimum (1e-5) est intérieur à la grille.

## 3. Validation croisée groupée par date (Train uniquement)

Configuration retenue (`hog_lbp`, C = 1e-5) : `GroupKFold(n_splits=5)` sur les 12 000 exemples de Train, avec `capture_date` comme groupe (16 journées par pli de test). Le pipeline complet est réajusté dans chaque pli.

| Pli | Train | Test du pli | Accuracy (%) | F1 macro (%) | Converge |
|---:|---:|---:|---:|---:|:---:|
| 0 | 9 578 | 2 422 | 93,19 | 93,19 | oui |
| 1 | 9 594 | 2 406 | 95,59 | 95,59 | oui |
| 2 | 9 616 | 2 384 | 96,35 | 96,35 | oui |
| 3 | 9 635 | 2 365 | 94,76 | 94,75 | oui |
| 4 | 9 577 | 2 423 | 92,12 | 92,12 | oui |
| **Moyenne ± écart-type** | | | **94,40 ± 1,55** | **94,40 ± 1,55** | |

La performance varie de 92,1 % à 96,4 % selon les journées tenues à l'écart. La validation croisée donne 94,40 %, sous le score Validation de 96,80 %. Le score Validation repose sur 9 journées seulement, et C y a été choisi : il est donc légèrement optimiste.

## 4. Gel de la configuration

Règle de sélection fixée dans le code **avant** la lecture de Test (`select_best`) :
1. F1 macro Validation maximal ;
2. puis accuracy ;
3. puis plus petite dimension ;
4. puis inférence la plus rapide ;
5. puis plus petit C.

- `hog_lbp` (F1 macro 96,80 %) devance `hog` (96,66 %). Les deux ne sont pas à égalité : le critère de dimension n'a donc pas servi.
- L'écart est faible : 4 erreurs de moins sur 3 000 (96 contre 100). Il n'est pas significatif (McNemar p = 0,29, [ETUDE_COMPARATIVE.md](ETUDE_COMPARATIVE.md) §7). Garder LBP ne coûte que 10 dimensions, et l'étude comparative arrive à la même conclusion.
- `lbp` seul (86,97 %) est nettement insuffisant.

**Configuration gelée :** `mode = "hog_lbp"`, `C = 1e-5`, pipeline entraîné **sur Train seul**, sans réentraînement sur Train + Validation. Le modèle a convergé en 5 itérations, sans avertissement, avec un entraînement de 5,0 s.

## 5. Bilan final sur Test (évaluation unique)

| Métrique | Test | Validation (rappel) | Baseline Test |
|---|---:|---:|---:|
| Accuracy | **95,47 %** | 96,80 % | 50,00 % |
| Précision classe 1 (occupée) | **99,14 %** | 99,44 % | — |
| Rappel classe 1 (occupée) | **91,73 %** | 94,13 % | 0,00 % |
| F1 classe 0 (libre) | **95,63 %** | 96,88 % | — |
| F1 classe 1 (occupée) | **95,29 %** | 96,71 % | — |
| F1 macro | **95,46 %** | 96,80 % | 33,33 % |
| Inférence SVM | 0,104 s au total, **0,035 ms/vignette** | 0,023 ms/vignette | — |

Matrice de confusion Test, lignes = vérité et colonnes = prédiction :

| | prédit 0 libre | prédit 1 occupée |
|---|---:|---:|
| **vrai 0 libre** | TN = 1 488 | FP = 12 |
| **vrai 1 occupée** | FN = 124 | TP = 1 376 |

![Matrice de confusion Test](figures/matrice_confusion_test.png)

**Lecture.** Le modèle est **prudent dans un seul sens** : il annonce rarement une place occupée à tort (12 FP, précision de 99,1 %), mais il manque 124 places occupées (rappel de 91,7 %). Pour un service de guidage, ces FN annoncent des places libres qui ne le sont pas. Ce déséquilibre se voyait déjà sur Validation (8 FP, 88 FN). Le Test perd 1,3 point par rapport à Validation : c'est l'ordre de grandeur attendu entre une Validation qui a servi au choix de C et des journées jamais vues. Le résultat reste dans la plage de la validation croisée (92,1 % à 96,4 %).

Le temps d'inférence du SVM est négligeable. Le coût réel est l'extraction HOG / LBP : environ 6 ms par vignette (étude comparative, mesure bruitée), et de 0,4 à 1,5 s pour 100 places dans la démonstration ci-dessous selon la charge de la machine.

## 6. Modèle sauvegardé et API

- `models/svm_pipeline.joblib` : **137,6 Ko** (140 925 octets), SHA-256 `0ba2e8ef…c9b78ebb` (valeur complète dans `model_info.json`).
- `models/model_info.json` contient le mode, la dimension, C, la graine, les dates, les versions, les paramètres HOG / LBP, la convergence, la grille de C, la validation croisée, toutes les métriques Validation et Test, ainsi que le chemin et l'empreinte du pipeline.
- **Sécurité `joblib`** : le chargement d'un fichier joblib (pickle) **exécute du code**. Il ne faut charger que des fichiers de confiance, produits par l'équipe, et vérifier l'empreinte SHA-256. `load_pipeline` vérifie en plus que l'objet est bien le pipeline `scale` → `svm` attendu.

```python
from smartparking.classifier import load_pipeline, predict
from smartparking.features import extract_features

pipe = load_pipeline("models/svm_pipeline.joblib")
X = extract_features(crops_bgr_96x96, mode="hog_lbp")   # (N, 4366) float32
y = predict(pipe, X)                                       # int64, valeurs 0 ou 1
```

`predict` refuse (`ValueError`) une entrée non 2D, de mauvaise dimension (≠ `pipeline.n_features_in_`) ou contenant `NaN` / `Inf`.

## 7. Démonstration de bout en bout (`smartparking.demo_predict`)

Chaîne de la page 13 : `load_config`, `check_view`, `extract_spots`, `extract_features`, `predict`, puis `attach_predictions`. **Aucune annotation COCO n'est lue.**

### Mode normal (`check_view` appliqué, comportement par défaut)

| Image | `check_view` | Libres | Occupées | Total | Descripteurs | SVM | Sortie |
|---|---|---:|---:|---:|---:|---:|---|
| `2012-09-12_06_05_16` | acceptée | 100 | 0 | 100 | 1 454,7 ms | 22,0 ms | `demo_predict_v2` |
| `2012-10-13_07_03_36` | acceptée | 100 | 0 | 100 | 1 245,2 ms | 6,3 ms | `demo_predict_v2` |
| `2012-10-12_06_57_32` (référence) | acceptée (3 272 points cohérents, déplacement 0,000 px) | 100 | 0 | 100 | 411,1 ms | 7,5 ms | `demo_predict_v2_ref_31oct` |
| `2012-10-31_06_22_58` | acceptée (505 points cohérents, déplacement 2,63 px) | 99 | **1** (P081) | 100 | 416,0 ms | 3,1 ms | `demo_predict_v2_ref_31oct` |
| `2012-09-14_13_21_22` | **refusée** : correspondances insuffisantes | — | — | — | — | — | — |
| `2012-10-11_13_36_46` | **refusée** : correspondances insuffisantes | — | — | — | — | — | — |

Les sorties sont dans `artifacts/`. Les durées d'extraction varient fortement avec la charge de la machine : 0,4 à 1,5 s pour 100 places. Le bandeau de chaque image indique le modèle utilisé (SVM linéaire, mode `hog_lbp`, C = 1e-5).

Les quatre images acceptées ont été prises tôt le matin (de 6 h 05 à 7 h 03). Le parking y est presque vide. Sur le 31 octobre, **une voiture blanche est garée sur P081 : elle est prédite occupée (rouge), et les 99 autres places, visiblement vides, sont prédites libres.** C'est la seule vérification visuelle de la classe « occupée » obtenue avec `check_view` actif. Elle porte sur **une seule voiture** : c'est une observation, pas une mesure.

Les deux images de mi-journée (14 septembre et 11 octobre) sont refusées par le contrôle de cadrage. Elles semblent pourtant montrer **le même point de vue**, avec davantage de véhicules : seules 20 et 23 correspondances ORB passent le filtre, sous le seuil de 30. Il s'agit d'un **faux rejet probable du contrôle heuristique** quand la scène se remplit, et non d'un changement de caméra démontré ([LIVRAISON_EQUIPE.md](LIVRAISON_EQUIPE.md), section sur le contrôle d'image). Les seuils de `check_view` n'ont pas été modifiés.

### Diagnostic visuel sur les images de mi-journée (`check_view` contourné)

Pour comprendre ce que donnerait le modèle sur un parking chargé, l'option explicite `--ignorer-check-view-diagnostic` a été utilisée sur ces deux images. Cette option est désactivée par défaut. Chaque image porte alors la mention « DIAGNOSTIC (check_view contourne) », et `rapport.json` contient `"check_view_applique": false` et `"statut": "diagnostic"`. `check_view` est tout de même exécuté pour information, et il refuse toujours les deux vues. Sorties : `artifacts/demo_diagnostic_midi/`.

| Image | Prédit libres | Prédit occupées | Constat visuel (agrandissement ×3, rangée par rangée) |
|---|---:|---:|---|
| `2012-09-14_13_21_22` | 61 | 39 | Boîtes alignées sur les places. Voitures en rouge et places vides en vert, sauf **un faux positif visible : P074**, asphalte vide avec ligne blanche, score SVM +0,063, à peine au-dessus de 0 |
| `2012-10-11_13_36_46` | 47 | 53 | Boîtes alignées sur les places. **Aucune erreur évidente** : chaque voiture visible est en rouge, chaque place vide en vert |

**Ce que ce diagnostic montre :**
- **Alignement** : les 100 régions fixes tombent visuellement sur les mêmes places que sur la référence. Cela confirme que le refus de `check_view` est probablement un faux rejet dû à la scène chargée. Le recalage n'a pas pu être mesuré, faute de correspondances, et quelques régions chevauchent deux places (par exemple P089 à P092, P046 et P049). Leur verdict est donc ambigu par construction.
- **Classification** : sur un parking chargé, le modèle distingue visiblement voitures et places vides, avec une erreur repérée à l'œil sur 200 régions.

**Ce qu'il ne montre pas :**
- Les nombres de rouges et de verts **ne sont pas une accuracy**. Il n'y a aucune vérité terrain indépendante, l'inspection est humaine, à basse résolution, et elle peut manquer des erreurs.
- Ces images ne sont pas une démonstration validée, car le contrôle de cadrage les refuse.

**Recouvrement avec l'entraînement :** les quatre journées concernées sont affectées à Train. La référence, le 31 octobre et le 14 septembre fournissent chacun **une** vignette au manifeste Train : P039, P086 et P028, toutes étiquetées libres. La voiture de P081 (31 octobre) n'est donc pas un exemple d'entraînement, mais la scène et la journée ont été vues : aucune de ces images n'est un test de généralisation.

```powershell
# Démonstration normale (check_view obligatoire)
.\.venv\Scripts\python.exe -m smartparking.demo_predict --images `
  'demo_images\train\2012-10-12_06_57_32_jpg.rf.7a4964cda288c397ef66accc865df322.jpg' `
  'demo_images\train\2012-10-31_06_22_58_jpg.rf.2821758721554c7f2d8166f5e44203b0.jpg' `
  --output artifacts\demo_predict_nouveau
# Diagnostic seulement : check_view exécuté pour information mais non bloquant
.\.venv\Scripts\python.exe -m smartparking.demo_predict --ignorer-check-view-diagnostic --images `
  'demo_images\train\2012-09-14_13_21_22_jpg.rf.709b39265544413ef6f3510062c606dd.jpg' `
  'demo_images\train\2012-10-11_13_36_46_jpg.rf.eae960af261bb0c1758cfd144d1d8682.jpg' `
  --output artifacts\demo_diagnostic_nouveau
```

Les sorties (`*_predictions.png`, avec places en vert = libre et rouge = occupée, compteurs et temps, plus `rapport.json`) sont écrites dans un **nouveau dossier vide**, sous `artifacts/`, qui n'est pas versionné.

## 8. Limites

- **Jeu équilibré 50 / 50** par construction : l'accuracy et la précision ne reflètent pas la proportion réelle d'occupation d'un parking. Sur un parking presque vide ou presque plein, la précision et le taux de fausses alertes changent.
- **Décalage entre crops COCO et régions fixes.** Le modèle est entraîné sur des boîtes COCO (largeur médiane 38 px, ratio h/w médian 1,51). La démonstration utilise les régions de `parking_auto.json` (largeur médiane 23 px, ratio 1,94) ([ETUDE_COMPARATIVE.md](ETUDE_COMPARATIVE.md) §4). Les performances de Test ne s'appliquent pas automatiquement à ces crops.
- **Aucune généralisation démontrée à une nouvelle caméra ou à un nouveau site.** Les splits sont séparés par journée, pas par caméra, et la corrélation de scène entre journées persiste.
- **Rappel de la classe occupée (91,7 %)** nettement inférieur à la précision (99,1 %). Un seuil de décision ajusté sur Validation (`decision_function`) pourrait rééquilibrer les deux. Il n'a pas été fait, pour rester conforme à la procédure de base.
- Les temps d'entraînement et d'extraction sont mesurés sur une machine Windows partagée et sont indicatifs.

## 9. Risques connus du projet (synthèse)

Ces risques sont documentés ailleurs dans le dépôt ou dans le dossier de transmission. Ils sont rappelés ici parce qu'ils conditionnent l'interprétation des résultats ci-dessus.

- **Étiquette source suspecte `valid/77/4843`** : la boîte `original_split=valid`, `source_image_id=77`, `annotation_id=4843` est étiquetée libre alors qu'elle semble entourer un véhicule ([experiment_v1.md](experiment_v1.md), section « Audit et limites »). Elle figure dans le manifeste comme **1 vignette de Train, label 0**. Elle n'a pas été corrigée. Son effet sur un entraînement de 12 000 exemples est vraisemblablement négligeable, mais ce n'est pas mesuré. Elle rappelle que la vérité terrain COCO n'est pas validée humainement.
- **« 802 paires » d'images similaires** : ce chiffre est cité dans le dossier de transmission, mais **il n'apparaît dans aucun fichier du dépôt**. Il n'a donc pas pu être vérifié ici. Le seul audit de similarité versionné est l'échantillon pHash de [experiment_v1.md](experiment_v1.md) : 292 sources, signal heuristique non calibré. Dans les deux cas, la corrélation de scène entre splits n'est pas exclue.
- **Consultation antérieure de Test** : une comparaison géométrique COCO antérieure a consulté les boîtes (sans les classes) d'images de journées Validation et Test ([LIVRAISON_EQUIPE.md](LIVRAISON_EQUIPE.md), paragraphe suivant le tableau du contrôle d'image ; [localisation.md](localisation.md)). Le Test de la section 5 a été lu une seule fois par le modèle gelé, mais il n'est **pas strictement vierge** de toute décision d'intégration. Une évaluation finale strictement indépendante demanderait des données supplémentaires jamais consultées.
- **`camera_id` est déclaratif** : `extract_spots(..., camera_id=...)` refuse seulement un identifiant différent de celui de la configuration. Il **ne reconnaît pas la caméra** : une autre image 640 × 640 portant la bonne étiquette reste acceptée ([localisation.md](localisation.md), section sur les dimensions et l'identifiant de caméra). L'identité de la caméra doit venir d'une source de capture fiable. `check_view` (ORB) reste un contrôle heuristique, qui peut aussi refuser à tort une scène chargée (section 7).
