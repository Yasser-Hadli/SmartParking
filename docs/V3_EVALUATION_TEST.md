# SmartParking — évaluation finale unique V1 / V2 / V3 sur le Test

Tous les chiffres de ce document sont lus dans `docs/figures/v3/evaluation_test.json`, produit par
`python -m smartparking.evaluation_test` le 2026-12-26 (fin à 13:25). Les décisions place par place sont dans
`docs/figures/v3/evaluation_test_decisions.csv.gz` (93 565 lignes) ; tous les totaux ci-dessous ont été recalculés
depuis ce fichier et concordent exactement avec le JSON.

**Cette évaluation a été exécutée une seule fois. Aucun modèle, seuil, géométrie ni paramètre n'a été modifié
après lecture des résultats.**

---

## 1. Intégrité : le Test n'a servi à rien avant cette évaluation

Preuves enregistrées **avant** l'extraction des XML Test (`docs/figures/v3/evaluation_test_integrite.json`, 10:14) :

| Contrôle | Résultat |
|---|---|
| XML extraits pour le développement V3 | 3 537 fichiers, aucune date Test |
| Sélections Train (141 images) et Validation (50 images) | aucune date Test |
| Table des images utilisées (`images_train_valid.csv`) | uniquement les splits train et valid |
| 18 caches de descripteurs (14 097 et 5 000 noms d'images) | aucune date Test |
| Images de la géométrie automatique (39 aube, 800 Train, 400 Valid) | aucune date Test |
| 5 images réelles de la démonstration | toutes de Validation, hors sélection |

**Ordre des opérations, traçable dans git** :
1. Le protocole complet (données, systèmes, métriques, statistiques, analyses secondaires) a été écrit dans la docstring de `smartparking/evaluation_test.py`. Il a été commité (`cbc5fdad`) **avant** toute extraction des XML Test.
2. Les 936 XML des 6 dates Test ont été extraits dans un dossier séparé, hors du dépôt.
3. L'évaluation a été lancée une fois. Le script refuse de se relancer si `evaluation_test.json` existe déjà.

Dates Test : 2012-09-18, 09-28, 10-27, 10-29, 11-09, 11-11.

## 2. Gel : empreintes SHA-256 des fichiers évalués

Les empreintes ont été calculées juste avant et juste après l'évaluation par le script. Elles sont identiques, et je les ai recalculées une troisième fois après coup : toujours identiques.

| Fichier | SHA-256 (16 premiers caractères) |
|---|---|
| `models/svm_pipeline.joblib` (V1) | `0ba2e8efbe1fc456` |
| `models/model_info.json` (V1) | `787ebd2e2ca18b38` |
| `configs/parking_auto.json` (géométrie V1) | `c1b30d661c9c47fa` |
| `models/v2/svm_pipeline.joblib` | `19a4f6b289044881` |
| `models/v2/model_info.json` | `5bffc93f7c1019c0` |
| `configs/parking_v2_ajuste.json` (géométrie V2) | `7df0a12493894971` |
| `configs/parking_complet.json` | `d90bfc6f7762c6ec` |
| `models/v3/svm_pipeline.joblib` | `519f43fc02e16c21` |
| `models/v3/model_info.json` | `5ea7e85b914277e4` |
| `models/v3/fond_vide_1280.png` | `a2d964b8804b7f16` |
| `models/v3/reference_1280.jpg` | `b5a4247f3125dcb7` |
| `configs/parking_v3_256.json` | `0dc51c4076bf9acd` |
| `annotations/v3/correspondance_p001_p100_xml.csv` | `7eff6a6702fbf927` |
| `data/experiment_v1/manifest.csv` | `61ec136b07d91f89` |

Les empreintes complètes sont dans le JSON (`empreintes_avant`, `empreintes_apres`).

## 3. Données évaluées (identiques pour les trois versions)

| Élément | Valeur |
|---|---|
| Images Test (toutes les images PUCPR des 6 dates ayant un XML) | **936** (148 / 150 / 156 / 161 / 161 / 160 par date) |
| Images sans XML | 0 |
| Couples image × place (P001–P100) | 93 600 |
| Exclus : état absent dans le XML | **35** (jamais comptés comme libres) |
| **Décisions évaluées** | **93 565** : 49 668 libres, 43 897 occupées (46,9 %) |

**Vérité terrain** : les états des XML officiels PKLot, reliés à P001–P100 par la table de correspondance géométrique.

**Comment chaque version reçoit l'image** :
- **V1** : `demo_predict.classify_frame` sur l'image redimensionnée en 640×640, avec les boîtes de `parking_auto.json` ;
- **V2** : `pipeline_v2.classify_frame_v2` sur la même image 640×640, avec `parking_v2_ajuste.json` et son seuil gelé ;
- **V3** : `pipeline_v3.analyse` sur l'image originale 1280×720.

**Analyse principale** : chaque version donne une prédiction pour chaque image, même quand son contrôle de cadrage refuserait l'image. Les verdicts de cadrage sont enregistrés à part (§7).

**Règle « incertaine »** : une place V3 « incertaine » compterait comme une erreur. Il n'y en a eu aucune, car la marge d'incertitude gelée est de 0.

## 4. Résultats principaux (93 565 décisions)

| Version | Exactitude | Précision (occupée) | Rappel (occupée) | F1 macro | VN | FP | FN | VP |
|---|---|---|---|---|---|---|---|---|
| V1 | **97,95 %** | 99,40 % | 96,21 % | 97,94 % | 49 412 | 256 | 1 662 | 42 235 |
| V2 | **98,15 %** | 99,26 % | 96,77 % | 98,14 % | 49 350 | 318 | 1 417 | 42 480 |
| **V3** | **99,73 %** | 99,47 % | **99,96 %** | **99,73 %** | 49 433 | 235 | **16** | 43 881 |

Matrices de confusion : lignes = vérité (libre, occupée), colonnes = prédiction (libre, occupée).

- **Nombre d'erreurs** : V1 1 918, V2 1 735, V3 251.
- **Erreurs de V1 et V2** : surtout des **voitures non vues** (FN).
- **Erreurs de V3** : presque uniquement des **faux positifs** (235 sur 251). C'est le même biais que sur Validation.

## 5. Intervalles de confiance à 95 % (bootstrap groupé par date)

On rééchantillonne les 6 dates entières : B = 10 000, graine 20261225. Cela tient compte du fait que les images d'une même journée se ressemblent.

| Version | Exactitude, IC 95 % | F1 macro, IC 95 % |
|---|---|---|
| V1 | [97,30 % ; 98,64 %] | [97,03 % ; 98,34 %] |
| V2 | [97,45 % ; 98,82 %] | [97,26 % ; 98,59 %] |
| V3 | [99,58 % ; 99,86 %] | [99,48 % ; 99,86 %] |

| Différence | Exactitude, IC 95 % | F1 macro, IC 95 % | Part des tirages > 0 |
|---|---|---|---|
| V3 − V1 | [+1,05 ; +2,46] points | [+1,39 ; +2,70] points | 100 % |
| V3 − V2 | [+0,82 ; +2,33] points | [+1,03 ; +2,48] points | 100 % |
| V2 − V1 | [−0,28 ; +0,64] point | [−0,31 ; +0,70] point | 78,8 % |

## 6. Test de McNemar (exact, apparié sur les 93 565 décisions)

| Comparaison | Erreurs du 1er seulement | Erreurs du 2nd seulement | p exact |
|---|---|---|---|
| V3 vs V1 | 143 | 1 810 | < 10⁻³⁰⁰ (0 en double précision) |
| V3 vs V2 | 149 | 1 633 | ≈ 8,8 × 10⁻³¹⁶ |
| V2 vs V1 | 1 348 | 1 531 | 6,9 × 10⁻⁴ |

**Lecture** :
- **V3 contre V1 et V2** : V3 est meilleure que les deux, et les deux méthodes l'établissent. Le bootstrap par date exclut 0 et McNemar est extrêmement significatif.
- **V2 contre V1** : la conclusion est **fragile**. McNemar donne p < 0,001, mais il suppose des décisions indépendantes. Or les 100 places d'une même image, et les images d'une même journée, ne le sont pas. Le bootstrap par date, qui respecte cette dépendance, inclut 0. **On ne peut donc pas affirmer que V2 est meilleure que V1 sur ce Test.**

## 7. Analyses secondaires (prévues dans le protocole)

### 7.1 Contrôle de cadrage : images que chaque version accepterait en usage réel

| Version | Images acceptées | Exactitude sur les images acceptées |
|---|---|---|
| V1 | 256 / 936 (27 %) | 99,43 % (25 595 décisions) |
| V2 | 442 / 936 (47 %) | 99,15 % (44 186 décisions) |
| V3 | **927 / 936 (99 %)** | 99,73 % (92 665 décisions) |

**Intersection** : 24 797 décisions sur des images acceptées par les trois versions.

| Version | Exactitude | F1 macro |
|---|---|---|
| V1 | 99,52 % | 97,99 % |
| V2 | 99,42 % | 97,55 % |
| V3 | 99,88 % | 99,49 % |

- **Usage réel** : V1 et V2 refuseraient la majorité des images Test. V3 en analyse 99 %.
- **Erreurs de V3** : aucune ne tombe sur ses 9 images refusées.

### 7.2 Modèle V2 appliqué aux boîtes V1 (`V2_boites_v1`)

Système secondaire, prévu dans le protocole pour séparer l'effet du modèle de celui de la géométrie.

| Système | Exactitude | FP | FN |
|---|---|---|---|
| V2 avec sa géométrie `parking_v2_ajuste.json` | 98,15 % | 318 | 1 417 |
| Modèle V2 avec les boîtes `parking_auto.json` | **99,57 %** | 195 | 209 |

**Constat important, et défavorable à un choix fait pendant cette session** : la géométrie V2 « recalée au sol » **dégrade** le modèle V2. Sur les boîtes d'origine, le même modèle se trompe 4 fois moins.

Deux conséquences :
- l'écart V3 − V2 vient en grande partie de la géométrie (polygones XML officiels, images 1280×720), et pas seulement du classifieur ;
- l'écart entre V3 (99,73 %) et `V2_boites_v1` (99,57 %) est faible. Aucun test statistique n'avait été pré-enregistré pour cette paire : ce chiffre est donc **descriptif seulement**.

Ce constat est documenté ici. **Rien n'a été modifié** en conséquence.

### 7.3 Par rangée (exactitude)

| Rangée | Décisions | V1 | V2 | V3 | V2_boites_v1 |
|---|---|---|---|---|---|
| R1 | 20 585 | 99,15 % | 99,43 % | 99,63 % | 99,76 % |
| R2 | 20 585 | 97,08 % | 95,90 % | 99,79 % | 99,61 % |
| R3 | 20 581 | 98,89 % | 99,48 % | 99,69 % | 99,68 % |
| R4 | 20 583 | 96,20 % | 96,87 % | 99,70 % | 99,17 % |
| R5 (pavée) | 11 231 | 98,83 % | 99,80 % | 99,95 % | 99,66 % |

### 7.4 Par météo et par tranche horaire (exactitude)

| Groupe | Décisions | V1 | V2 | V3 |
|---|---|---|---|---|
| Nuageux | 21 097 | 98,58 % | 98,98 % | 99,92 % |
| Pluvieux | 16 091 | 97,07 % | 96,64 % | 99,70 % |
| Ensoleillé | 56 377 | 97,96 % | 98,26 % | 99,67 % |
| avant 9 h | 20 587 | 98,40 % | 98,44 % | 99,84 % |
| 9 h – 16 h | 50 285 | 98,16 % | 98,26 % | 99,88 % |
| 16 h et après | 22 693 | 97,08 % | 97,63 % | **99,31 %** |

**Les fins d'après-midi sont le point faible de V3.** Les 5 images où V3 se trompe le plus datent du 11/11 entre 16 h et 18 h et du 29/10 vers 16 h 40 : ombres longues et lumière rasante.

### 7.5 Par date (exactitude)

| Date | V1 | V2 | V3 |
|---|---|---|---|
| 2012-09-18 | 97,78 % | 97,96 % | 99,94 % |
| 2012-09-28 | 98,00 % | 98,55 % | 99,87 % |
| 2012-10-27 | 99,15 % | 98,48 % | 99,84 % |
| 2012-10-29 | 96,89 % | 97,88 % | 99,66 % |
| 2012-11-09 | 97,07 % | 96,64 % | 99,70 % |
| 2012-11-11 | 98,84 % | 99,39 % | 99,40 % |

### 7.6 Où se trouvent les erreurs de V3

- **Faux positifs** : ils touchent 68 places, mais se concentrent sur quelques-unes : P048 (34), P071 (19), P087 (11), P009 (10), P024 (10).
- **Faux négatifs** : 16 en tout, sur 12 places.

P048, P071 et P087 sont aussi les places où V1 fait le plus de faux positifs. Ce sont des emplacements visuellement difficiles, et non un défaut propre à V3.

### 7.7 Temps d'analyse par image (ce portable, CPU)

| Version | Médiane | 95e centile |
|---|---|---|
| V1 | 574 ms | 1 698 ms |
| V2 | 566 ms | 1 599 ms |
| V3 (206 places, cadrage pleine résolution) | 1 961 ms | 4 801 ms |

Les 95e centiles sont probablement gonflés : l'évaluation a tourné en partie sur batterie et a été interrompue par des mises en veille (§8).

## 8. Déroulement et incident

- **Durée** : l'évaluation a duré de 10:16 à 13:25. Environ 1 h 45 correspond à des **mises en veille du portable** (capot fermé de 10:33 à 11:01 et de 11:24 à 12:35, plus des veilles d'inactivité sur batterie). Les événements Kernel-Power du journal Windows en font foi.
- **Effet sur les résultats** : le processus a été suspendu puis a repris, sans perte ni nouveau calcul. Les résultats ne dépendent pas de la durée.
- **Mesure prise en cours de route** : à 13:05, un processus séparé a empêché la veille automatique (`SetThreadExecutionState`). Il n'a touché ni au processus d'évaluation ni à aucun réglage Windows, et s'est arrêté seul à 13:25:18.
- **Faiblesse du script** : il ne sauvegarde rien avant la fin. Une coupure de batterie aurait tout fait perdre. À corriger pour une éventuelle évaluation future, pas pour celle-ci.

## 9. Limites de la comparaison (à dire au jury)

1. **Le Test n'est pas vierge dans l'histoire du projet.** Il a servi à évaluer V1 (95,47 %) et V2 (98,60 %) sur les vignettes du manifeste. L'équipe l'avait déjà consulté, et la conception de V2 a été motivée en partie par les erreurs de V1 sur ces vignettes. V3 n'a jamais vu le Test, mais ses choix héritent indirectement de cette histoire.
2. **Les chiffres V1 et V2 ne sont pas comparables aux anciens résultats (95,47 % et 98,60 %).** Ici :
   - les images sont les originaux PKLot redimensionnés en 640×640, et non les vignettes de l'export Roboflow ;
   - les étiquettes sont les XML officiels, et non celles du manifeste (dont 237 vignettes Train et Validation étiquetées « libre » à tort avaient été repérées) ;
   - toutes les places de chaque image sont évaluées, au lieu d'un échantillon équilibré 50/50.
3. **Seulement 6 dates** : les intervalles par date reposent sur 6 groupes, ce qui les rend approximatifs.
4. **McNemar suppose des décisions indépendantes**, ce qui est faux ici (voir §6). On s'appuie d'abord sur le bootstrap par date.
5. **Jours consécutifs entre les splits** (par exemple Validation le 17/09, Test le 18/09) : des voitures garées la nuit peuvent apparaître des deux côtés.
6. **Seules P001–P100 sont mesurées.** Les 106 places estimées de V3 n'ont pas de vérité terrain : leur exactitude reste inconnue.
7. **Une seule caméra, un seul parking** : aucune généralisation à une autre vue n'est démontrée.
8. **V3 est analysée sur son modèle augmenté de pseudo-étiquettes.** Sur Validation, cela n'avait pas d'effet significatif (McNemar p = 0,45).

## 10. Conclusion

- **V3 est significativement meilleure que V1 et V2** sur les mêmes 936 images et les mêmes 93 565 étiquettes : 99,73 % [99,58 ; 99,86], contre 97,95 % et 98,15 %.
- **Elle ne rate presque aucune voiture** : 16 faux négatifs.
- **Elle analyse 99 % des images**, là où le contrôle de cadrage de V1 et V2 en refuserait la majorité.
- **Son point faible** : les faux positifs de fin d'après-midi, sur quelques places précises.
- **V2 n'est pas démontrée meilleure que V1.** Sa géométrie ajustée lui fait perdre une partie du bénéfice de son modèle (§7.2).
