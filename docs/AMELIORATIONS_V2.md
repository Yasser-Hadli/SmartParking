# Pipeline v2 : améliorations et comparaison avec la v1

La v1 du polycope reste la référence et n'a pas été modifiée. Les fichiers suivants sont identiques à `origin/dev` :
`features.py`, `classifier.py`, `demo_fixed.py`, `demo_predict.py`, `models/svm_pipeline.joblib`,
`models/model_info.json`, `configs/parking_auto.json`, `data/` et `requirements.txt`.

La v2 est entièrement contenue dans [`smartparking/pipeline_v2.py`](../smartparking/pipeline_v2.py), `models/v2/`,
[`smartparking/config_v2.py`](../smartparking/config_v2.py) et `configs/parking_v2_ajuste.json` (§9).
L'interface `smartparking/app_demo.py` propose un seul sélecteur **Version 2 (Améliorée) | Version 1 (Initiale)** :
la Version 2 enchaîne le pipeline v2 et `configs/parking_complet.json` (256 places, §10), la Version 1 le pipeline v1 et `configs/parking_auto.json`.

Tous les chiffres ci-dessous proviennent de `models/v2/model_info.json`, de `models/model_info.json` et de
`artifacts/demo_v2/rapport_v2.json`.

## 1. Ce qui change

| Étape | v1 (référence) | v2 (amélioré) |
|---|---|---|
| Contrôle de cadrage | ORB sur toute l'image, déplacement max 4 px, aucune correction | ORB **uniquement sur les zones statiques** (les 100 régions élargies de 3 px sont exclues), déplacement max 12 px, puis **correction par `warpAffine`** avant `extract_spots` |
| Vignette | 96×96 BGR uint8 (inchangé) | 96×96 BGR uint8 (inchangé) |
| Descripteurs | HOG + LBP sur la vignette entière | même HOG + LBP, après un **masque elliptique centré (47, 47)** ; LBP compté seulement dans l'ellipse (4 366 dimensions) |
| Décision | `predict` (seuil 0 de `decision_function`) | occupée si `decision_function > −0,25` (seuil choisi sur Validation) |

Les descripteurs v2 sont exactement ceux de la variante « masque ellipse » de l'étude comparative.
Un test vérifie cette égalité : `tests/test_pipeline_v2.py`.

Les seuils de cadrage v2 (au moins 30 points cohérents, ratio ≥ 0,35, résidu ≤ 2 px, déplacement ≤ 12 px) ont été fixés avant les essais.
Un décalage de 25 px reste refusé (test unitaire).

## 2. Protocole

- **Train (12 000)** sert à ajuster `StandardScaler` et `LinearSVC` (`dual='auto'`, `max_iter=20000`, `random_state=20261225`).
- **Validation (3 000)** sert à deux choix successifs :
  - C ∈ {1e-7 … 1e-1}, choisi par F1 macro au seuil 0 ;
  - le seuil t ∈ [−0,60 ; +0,60] par pas de 0,05, choisi par F1 macro ; à égalité, le seuil le plus proche de 0 l'emporte.
- **Contrôle de fuite** (même fonction que la v1) : 0 date et 0 image source communes entre les splits.
- **Gel** : `models/v2/svm_pipeline.joblib` (SHA-256 `19a4f6b2…48ae02`) et `models/v2/model_info.json` ont été écrits à 2026-12-25T19:33:46Z.
  Le pipeline gelé reproduit exactement les scores de sélection.
- **Test (3 000)** : lu **une seule fois**, à 2026-12-25T19:33:52Z, par le pipeline rechargé depuis le disque après vérification SHA-256.
  Une seconde évaluation est refusée par le code.

Valeurs retenues : **C = 1e-5** et **seuil = −0,25**. Aucun des deux n'est en bord de grille.
L'entraînement converge en 5 itérations, sans avertissement de convergence.

## 3. Validation (3 000 vignettes, utilisées pour les choix)

| Pipeline | Accuracy | Précision 1 | Rappel 1 | F1 macro | [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|
| v1 (hog_lbp, C=1e-5, seuil 0) | 96,80 % | 99,44 % | 94,13 % | 96,80 % | [[1492, 8], [88, 1412]] |
| v2, masque seul (seuil 0) | 98,20 % | 99,66 % | 96,73 % | 98,20 % | [[1495, 5], [49, 1451]] |
| **v2, masque + seuil −0,25** | **99,30 %** | 99,33 % | 99,27 % | 99,30 % | [[1490, 10], [11, 1489]] |

- **Masque elliptique** : il apporte +1,40 point.
- **Seuil** : il ajoute +1,10 point, en échangeant des FN contre des FP (49 FN et 5 FP au seuil 0 ; 11 FN et 10 FP au seuil −0,25).
- **McNemar exact v1 / v2 (Validation)** : sur 85 vignettes, la v1 et la v2 ne donnent pas la même réponse. La v2 a juste et la v1 faux dans 80 cas, l'inverse dans 5 cas, p = 1,8e-18.

Le C et le seuil ont tous deux été choisis sur ces 3 000 vignettes : 99,30 % est donc une estimation **optimiste**.

## 4. Stabilité : GroupKFold(5) par `capture_date` sur Train

Dans chaque pli, le pipeline complet est ajusté et le même seuil est appliqué.

| Pipeline | Accuracy | F1 macro |
|---|---|---|
| v1 | 94,40 % ± 1,55 | 94,40 % ± 1,55 |
| v2 | 95,75 % ± 1,22 | 95,74 % ± 1,22 |

La validation croisée par date est nettement plus basse que la Validation pour les deux versions.
Validation ne couvre que 9 dates, et chaque pli est entraîné sur 80 % de Train. L'écart v1/v2 reste en faveur de la v2.

## 5. Test : évaluation unique

| Pipeline | Accuracy | Précision 1 | Rappel 1 | F1 0 | F1 1 | F1 macro | [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|---|---|
| v1 | 95,47 % | 99,14 % | 91,73 % | 95,63 % | 95,29 % | 95,46 % | [[1488, 12], [124, 1376]] |
| **v2** | **98,60 %** | 98,34 % | 98,87 % | 98,60 % | 98,60 % | 98,60 % | [[1475, 25], [17, 1483]] |

Les FN passent de 124 à 17, mais les FP passent de 12 à 25 : la v2 déclare plus volontiers une place occupée.
L'inférence SVM prend 0,022 ms par vignette ; la matrice de confusion est dans `figures/v2/matrice_confusion_test_v2.png`.

**Point de vigilance :** Test a maintenant été consulté deux fois, une fois pour la v1, une fois pour la v2.
L'idée de réduire les FN vient de la matrice de confusion Test de la v1 : la v2 n'est donc pas une estimation totalement « aveugle ».
Le choix de la v2 se justifie par la Validation et par McNemar (§3), pas par ce chiffre Test.
Aucun paramètre n'a été modifié après la lecture de Test.

## 6. Cadrage sur les 6 images de démonstration (contrôle appliqué, rien n'est contourné)

| Image | v1 : correspondances | v1 | v2 : points statiques cohérents / correspondances | Dérive corrigée | v2 |
|---|---|---|---|---|---|
| 12/09 06:05 | 386 | acceptée | 85 / 104 | 1,69 px | acceptée |
| 14/09 13:21 | 21 | **refusée** | **104 / 117** | 0,29 px | **acceptée** |
| 11/10 13:36 | 23 | refusée | 24 / 36 (< 30) | — | **refusée** |
| 12/10 06:57 (référence) | 3 272 | acceptée | 2 575 / 2 575 | 0,00 px | acceptée |
| 13/10 07:03 | 1 465 | acceptée | 847 / 920 | 0,88 px | acceptée |
| 31/10 06:22 | 552 | acceptée | 266 / 294 | 2,26 px | acceptée |

**14/09.** Le refus de la v1 ne venait pas d'une dérive de la caméra : la dérive réelle n'est que de 0,29 px.
Les voitures garées tenaient lieu de points de repère et faisaient échouer l'appariement ORB.
En excluant les places, la v2 trouve 104 points statiques cohérents et accepte la vue.
La correction appliquée est minime : le gain vient de **l'acceptation**, pas du recalage.

**11/10.** L'image reste refusée : 24 points cohérents, sous le seuil de 30.
Ce refus est conservé, et aucun seuil n'a été abaissé pour cette image.

## 7. Prédictions sur la démo (pas de vérité terrain, inspection visuelle à basse résolution)

- **12/09, 13/10, référence, 31/10** : prédictions identiques à la v1 (100, 100, 100 libres ; 99 libres et 1 occupée pour le 31/10, place P081).
- **14/09** : 61 libres et 39 occupées, le même total que la v1 en diagnostic. Deux places changent :
  - **P074** : occupée en v1, libre en v2 (score −0,339). La place est vide à l'œil : **le faux positif de la v1 est corrigé.**
  - **P084** : libre en v1, occupée en v2 (score −0,233, juste au-dessus du seuil −0,25).
    La place est vide à l'œil (asphalte, ligne blanche, voitures voisines sur les bords) : **c'est un nouveau faux positif.**
  - Sur cette image, la v2 échange donc une erreur visible contre une autre.
    Ces comptes ne sont pas une accuracy : il n'y a pas de vérité terrain pour les images de démonstration.

## 8. Limites

- **Validation optimiste** : C et seuil ont été choisis dessus ; la meilleure estimation est le Test unique (98,60 %), avec la réserve du §5.
- **Seuil −0,25** : il favorise la classe occupée (Test : FP 12 → 25). C'est un compromis, pas un gain gratuit.
- **Masque statique** : il n'exclut que les 100 régions configurées. Les voitures garées ailleurs restent dans les zones « statiques ».
  Le 11/10 montre que cela ne suffit pas toujours.
- **Tolérance de dérive** : elle passe de 4 px à 12 px, et la vue est recalée avant découpe.
  La précision n'a pas été mesurée avec vérité terrain pour des dérives réelles de 4 à 12 px : les dérives observées vont de 0 à 2,26 px.
- **Ellipse** : c'est un proxy géométrique, pas un polygone orienté réel. HOG voit le bord artificiel de l'ellipse, de façon identique à l'entraînement et à l'inférence.
- **Décalage de distribution** : il reste entre les crops COCO d'entraînement (médiane 38 px de large, ratio 1,51) et les régions fixes (23 px, ratio 1,94) ; voir `ETUDE_COMPARATIVE.md`.
- **Fichier joblib** : `models/v2/svm_pipeline.joblib` est un pickle. Ne charger que des fichiers de confiance ; l'empreinte SHA-256 est vérifiée au chargement.

## 9. Configuration v2 recalée au sol (`configs/parking_v2_ajuste.json`)

La configuration v1 (`configs/parking_auto.json`, 100 boîtes COCO de Yasser) est conservée intacte.
La v2 est un **second fichier**, produit automatiquement par [`smartparking/config_v2.py`](../smartparking/config_v2.py).
Ses 100 polygones sont repris tels quels dans `parking_complet.json`, que charge la **Version 2** de l'interface ; la **Version 1** garde `parking_auto.json`.
La configuration v2 n'est disponible qu'avec le pipeline v2 ; le pipeline v1 force la configuration v1.

### 9.1 Pourquoi les boîtes v1 débordaient

- **Boîtes droites, places inclinées.** Les annotations COCO sont des rectangles alignés sur les axes de l'image.
  Avec la perspective de la caméra, les places sont des parallélogrammes inclinés. Un rectangle qui contient une place inclinée
  couvre donc aussi des coins de l'allée et des places voisines, et coupe les lignes de peinture.
- **Chevauchements.** 16 paires de boîtes v1 ont un IoU ≥ 0,15 (IoU maximal 0,22) : une même voiture tombe en partie dans deux régions.
- Les boîtes v1 ne tombent pas franchement dans l'allée centrale : le défaut principal est l'inclinaison et le chevauchement.

### 9.2 Comment la v2 corrige

1. Les lignes de peinture blanche sont isolées sur l'image de référence (chapeau haut-de-forme blanc, noyau 9×1).
2. Les boîtes v1 sont regroupées en 5 rangées ; l'inclinaison des lignes est mesurée localement dans chaque rangée.
3. Toutes les lignes convergent vers un **point de fuite** estimé par moindres carrés : (392,7 ; −543,2), résidu médian 15,9 px.
4. Dans chaque rangée, les lignes de peinture sont détectées le long des directions vers ce point de fuite :
   25, 25, 25, 24 et 15 lignes, espacées de 13 à 33 px.
5. Chaque boîte v1 est remplacée par la place comprise entre les deux lignes qui entourent son centre :
   un **polygone à 4 sommets**, avec le **même identifiant** (P001…P100). Deux boîtes dans la même place ou une boîte sans place font échouer la construction.
6. À l'inférence, `extract_spots_v2` redresse chaque polygone en vignette 96×96 (`getPerspectiveTransform` + `warpPerspective`).
   Pour des rectangles, elle reste octet pour octet identique à l'extraction v1 (test unitaire).
7. Le masque statique du cadrage exclut les polygones élargis de 3 px, au lieu des rectangles.

La construction est déterministe : la reconstruire redonne exactement le même fichier (test unitaire).

### 9.3 Gain observé

![Comparaison v1 / v2 sur le 14/09](figures/v2/comparaison_config_v1_v2_14sept.png)

- **Chevauchements** : 16 paires à IoU ≥ 0,15 en v1, **0** en v2 (IoU maximal 0,062).
- **Visuel (14/09, zoom ci-dessus)** : les polygones suivent les lignes de peinture et chaque voiture tient dans sa place.
- **Prédictions avec le modèle v2** (aucune vérité terrain : ce ne sont pas des mesures d'exactitude) :

| Image | Configuration v1 | Configuration v2 | Cadrage v2 (points cohérents / correspondances) |
|---|---|---|---|
| 12/09 06:05 | 100 libres / 0 | 100 / 0 | 88 / 107, accepté |
| 14/09 13:21 | 61 / 39 | **62 / 38** | 106 / 118, dérive 0,39 px, accepté |
| 11/10 13:36 | refusée | refusée | 22 / 35 (< 30) |
| 12/10 06:57 (référence) | 100 / 0 | 100 / 0 | 2 579 / 2 579 |
| 13/10 07:03 | 100 / 0 | 100 / 0 | 839 / 920 |
| 31/10 06:22 | 99 / 1 | 99 / 1 | 253 / 296 |

La seule différence est **P084 sur le 14/09** : occupée avec les boîtes v1 (score −0,233), libre avec le polygone v2 (score −0,667).
La place est vide à l'œil : le faux positif signalé au §7 disparaît.

### 9.4 Limites

- **Estimation automatique** : les polygones viennent d'une détection de lignes sur une seule image. Ils doivent être validés par un humain (Yasser).
- **Profondeur héritée** : l'étendue haut/bas de chaque polygone reprend les boîtes v1 (ajustement linéaire par rangée) ; seuls les côtés ont été recalés.
- **Décalage de distribution** : le modèle v2 a été entraîné sur des crops COCO droits, pas sur des places redressées.
  L'exactitude sur les vignettes redressées n'est pas mesurée.
- **Débordement réduit, pas supprimé** : en perspective, le toit d'une voiture haute se projette encore sur la place voisine.
- **Évaluation visuelle seulement**, sur 6 images.

## 10. Parking complet hors protocole (`configs/parking_complet.json`)

Les 100 places de `parking_auto.json` ne couvrent qu'une partie de la vue. Les rangées du haut et les extrémités des allées
n'y figurent pas. `configs/parking_complet.json` couvre toutes les places **entièrement visibles** : **256 places**,
plus que l'estimation initiale d'environ 135. Les 100 places du protocole (P001-P100) sont recopiées sans changement
depuis `parking_v2_ajuste.json`. Les 156 places ajoutées sont numérotées P101-P256, rangée par rangée.
Dans l'interface, la **Version 2** charge directement ce fichier (aucun menu à régler).

### 10.1 Construction ([`smartparking/config_complet.py`](../smartparking/config_complet.py))

- **Aucune annotation n'existe pour ces places.** PKLot n'annote que 100 places sur cette vue. Les vignettes Train/Valid
  viennent de plusieurs caméras (images de septembre 2012 à avril 2013) : leurs centres de boîtes, superposés sur la
  référence, ne tombent pas sur les places de cette vue.
- **Bandes de rangée** : les bords haut et bas des 4 rangées nouvelles ont été **relevés à la main** sur l'image de référence
  (constante `NEW_ROWS`). Les 5 rangées v1 sont prolongées vers les bords avec leur bande d'origine.
- **Lignes de peinture** : même point de fuite (392,7 ; −543,2) et même détection que la configuration v2.
  L'inclinaison mesurée localement dans chaque rangée s'écarte peu de celle du point de fuite (écart médian 0,011 à 0,050).
- **Filtres** : une place est gardée si sa largeur vaut 0,6 à 1,6 fois l'écart médian de sa rangée, si elle est
  entièrement dans l'image et si elle ne recouvre aucune place existante (IoU < 0,15). Aucune paire ne dépasse ce seuil.

| Rangée | Places ajoutées |
|---|---|
| sous la 1re bande d'herbe | 32 |
| au-dessus de la 2e bande d'herbe | 30 |
| sous la 2e bande d'herbe | 30 |
| au-dessus de la 3e bande d'herbe | 32 |
| prolongements des rangées v1 0 à 4 | 8, 7, 6, 3, 8 |

La rangée tout en haut, au-dessus de la 1re bande d'herbe, est coupée par le bord de l'image : elle n'est pas couverte,
alors que des voitures y sont garées le 14/09. La construction est déterministe (test unitaire).

### 10.2 Résultats avec le modèle v2 (aucune vérité terrain)

![Rangées du haut, référence et 14/09](figures/v2/parking_complet_rangees_haut.png)

| Image | Cadrage v2 (100 places) | Cadrage v2 (256 places) | Libres / Occupées (256) | Occupées parmi P101-P256 |
|---|---|---|---|---|
| 12/09 06:05 | 88 / 107 | 36 / 38 | 255 / 1 | 1 (P146) |
| 14/09 13:21 | 106 / 118 | 51 / 54 | 184 / 72 | 34 |
| 11/10 13:36 | refusée (22 / 35) | refusée (16 correspondances < 30) | — | — |
| 12/10 06:57 (référence) | 2 579 / 2 579 | 1 670 / 1 670 | 252 / 4 | 4 (P132, P139, P144, P146) |
| 13/10 07:03 | 839 / 920 | 518 / 574 | 254 / 2 | 2 (P145, P146) |
| 31/10 06:22 | 253 / 296 | 144 / 162 | 254 / 2 | 1 (P256) |

- **Parking vide (référence)** : 4 faux positifs visibles parmi les places ajoutées, avec des scores proches du seuil
  (−0,22 à +0,04 pour un seuil de −0,25). P139, P144 et P146 sont des taches sombres sur l'asphalte, P146 touche l'îlot
  en béton, et P132 est mordue par le feuillage de l'arbre.
- **14/09** : la plupart des voitures garées dans les rangées du haut sont marquées occupées. On voit au moins un faux positif
  net (P208, place vide près de l'îlot central). Le 14/09, les places P001-P100 donnent toujours 38 occupées, comme au §9.
- **Cadrage plus fragile** : le masque statique exclut maintenant les 256 places, donc presque tout le parking. ORB trouve
  1,5 à 2,4 fois moins de points cohérents. Toutes les images acceptées avec 100 places le restent, mais avec peu de marge
  (36 points pour 30 requis sur le 12/09).

### 10.3 Pistes testées pour les places lointaines, puis écartées (Train → Validation, Test non lu)

Constat préalable sur le 14/09 : dans les places couvertes des rangées du haut, aucune voiture garée n'est restée verte
à l'inspection visuelle. Les voitures sans couleur sont garées **hors configuration** (rangée coupée par le bord de
l'image, extrémité gauche d'une rangée) : aucun réglage du classifieur ne peut les colorer.

| Piste | Validation (3 000) | Petites vignettes (hauteur < 35 px : 124, dont 45 occupées) | Décision |
|---|---|---|---|
| v2 gelée (référence) | 99,30 % | 96,77 % (rappel occupée 91,11 %) | conservée |
| CLAHE (clip 2, tuiles 8×8) avant HOG/LBP, modèle réentraîné (C = 1e-5, seuil −0,20 choisis sur Validation) | 98,00 % ; McNemar 44 contre 5 en faveur de la v2, p = 7,6·10⁻⁹ | 95,16 % (rappel 86,67 %) | **écartée** : moins bonne partout |
| Seuil −0,40 pour les petites vignettes, −0,25 sinon (modèle v2 gelé) | 99,33 % ; McNemar 0 contre 1, p = 1,0 | 97,58 % (rappel 93,33 %) | **écartée** : gain non significatif |

Le seuil −0,40 a aussi été regardé sur la démo, à titre d'observation seulement (sans vérité terrain). Sur la référence
(parking vide), il ferait passer 5 places vides en occupées (P113, P199, P204, P207, P208) ; sur le 14/09, il ne
changerait que P152, vide à l'œil. Il ajouterait donc des faux positifs sans rattraper de voiture.

### 10.4 Limites

- **Hors protocole** : P101-P256 n'ont aucune vérité terrain et le modèle n'a vu aucune vignette de ces rangées.
  Les places des rangées nouvelles font 14 à 16 px de large (écart médian entre lignes ; les vignettes d'entraînement ont une largeur médiane de 38 px) :
  elles sont fortement agrandies pour atteindre 96×96. Leur exactitude n'est pas mesurée et elle est sans doute plus faible.
- **Relevé manuel** : les bandes des rangées nouvelles ont été lues à l'œil sur une seule image. Elles doivent être validées par un humain.
- **Occultations** : les places pavées de droite (P249-P256) et P132 sont en partie masquées par la végétation.
  Elles ont été gardées pour ne pas choisir la configuration d'après les prédictions.
- **Les métriques du projet restent celles des 100 places du protocole** (Validation, GroupKFold, Test unique).

## 11. Reproduire

```powershell
.\.venv\Scripts\python.exe -m smartparking.pipeline_v2 --train-v2              # refuse si models/v2/ existe déjà
.\.venv\Scripts\python.exe -m smartparking.pipeline_v2 --demo-v2 artifacts/demo_v2
.\.venv\Scripts\python.exe -m smartparking.config_v2 --output configs/parking_v2_ajuste.json   # refuse d'écraser la v1
.\.venv\Scripts\python.exe -m smartparking.config_complet --output configs/parking_complet.json
.\.venv\Scripts\python.exe -m smartparking.app_demo
.\.venv\Scripts\python.exe -m pytest -q
```
