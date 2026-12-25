# Étude comparative des choix de prétraitement et de descripteurs

Ce document justifie, mesures à l'appui, chaque choix du pipeline SmartParking : taille 96 × 96, boîte englobante plutôt que polygone, absence de filtrage, niveaux de gris, HOG + LBP et leurs paramètres. Chaque variante change **un seul** choix par rapport à la configuration de référence. Les mesures ont aussi fait apparaître des améliorations possibles. Elles sont signalées sans être appliquées, car le contrat d'entrée `(96, 96, 3)` BGR `uint8` et les modes de `features.py` restent inchangés.

Tous les chiffres viennent des fichiers produits dans ce dépôt :
[`resultats.csv`](figures/etude_comparative/resultats.csv), [`resultats.json`](figures/etude_comparative/resultats.json) et [`biais_geometrique.json`](figures/etude_comparative/biais_geometrique.json).

## 1. Objectif et protocole

| Élément | Choix |
|---|---|
| Données | `data/experiment_v1/manifest.csv` : **Train 12 000** (6 000 par classe) → **Validation 3 000** (1 500 par classe) |
| Test | **jamais lu** par l'étude (`test_lu: false` dans `resultats.json`), réservé à l'évaluation finale de Malak |
| Normalisation | `StandardScaler` ajusté sur Train uniquement, appliqué ensuite à Validation |
| Instrument de mesure | `LinearSVC` commun à toutes les variantes. Ce n'est **pas** le modèle final (voir [RESULTATS_MALAK.md](RESULTATS_MALAK.md)) |
| Grille de C | `1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1`. Le meilleur C est choisi **pour chaque variante** sur Validation. Aucune variante n'a son C sur une borne (`C_en_borne = False` partout) |
| Graine | `20261225` |
| Significativité | test exact de **McNemar** apparié contre la référence, sur les mêmes 3 000 vignettes. Seuil `p < 0,05`. Avec 24 comparaisons, le seuil prudent de Bonferroni vaut `0,05 / 24 ≈ 0,0021` |
| Robustesse | Validation perturbée par un bruit gaussien σ = 15 (`gaussien_sigma15`) et par 5 % de poivre et sel (`poivre_sel_5pc`). Le modèle reste entraîné sur Train propre |
| Temps (`ms/img`) | extraction seule (prétraitement + descripteurs), sur un processus, après chauffe : minimum de 5 passes sur 300 vignettes |

Reproduction :

```powershell
.\.venv\Scripts\python.exe -m smartparking.etude_comparative --output docs/figures/etude_comparative
.\.venv\Scripts\python.exe -m smartparking.etude_comparative --output docs/figures/etude_comparative --temps-seulement
.\.venv\Scripts\python.exe -m smartparking.controle_biais_geometrique --output docs/figures/etude_comparative
```

### Pourquoi la grille de C a été élargie (point méthodologique clé)

Un premier passage utilisait la grille `{0,001 ; 0,01 ; 0,1}`. Le C retenu tombait alors **sur la borne basse pour toutes les variantes**, et les conclusions étaient faussées. Avec ce même pipeline, la référence 96 × 96 donne :

| C | Accuracy Validation (`hog_lbp`) | Source |
|---:|---:|---|
| 1e-3 | 94,37 % | `models/model_info.json`, grille de Malak |
| **1e-5** | **96,80 %** | `resultats.csv` et `models/model_info.json` |

Les vecteurs de grande dimension (4 366 pour 96 × 96, 8 110 pour 128 × 128) demandent une régularisation beaucoup plus forte (C petit). Avec un C trop grand, ils sont pénalisés artificiellement. Au premier passage, 64 × 64 (1 774 dimensions) semblait meilleur que 96 × 96 : 95,73 % contre 94,37 %. Cette valeur de 95,73 % vient du journal de console du premier passage et n'est pas conservée dans `resultats.csv`. L'écart disparaît une fois que chaque variante est comparée à son vrai C optimal. **Toutes les comparaisons ci-dessous se font à C optimal.**

## 2. Les 15 000 boîtes d'origine (Train + Validation)

Les statistiques portent sur Train + Validation, soit 15 000 boîtes, pour ne rien calculer sur Test. Source : `biais_geometrique.json`.

| Mesure | Médiane | p5 | p95 | Min | Max |
|---|---:|---:|---:|---:|---:|
| `bbox_w` (px) | 38,0 | 19,0 | 74,0 | 16,0 | 93,0 |
| `bbox_h` (px) | 51,5 | 36,5 | 108,5 | 33,0 | 132,5 |
| ratio h/w | 1,509 | 0,855 | 2,275 | 0,741 | 2,769 |

| Par classe | `bbox_w` médiane | `bbox_h` médiane | ratio h/w médian | ratio h/w moyen |
|---|---:|---:|---:|---:|
| 0 libre (7 500) | 37,5 | 50,5 | 1,507 | 1,491 |
| 1 occupée (7 500) | 38,0 | 52,5 | 1,566 | 1,547 |

| `max(w, h)` ≤ | 32 | 48 | 64 | 96 | 128 |
|---|---:|---:|---:|---:|---:|
| % des boîtes | 0,00 | 30,44 | 79,37 | **94,03** | 99,14 |

Une place mesure typiquement 38 × 52 px dans l'image source. La vignette 96 × 96 est donc presque toujours un **agrandissement** : 94 % des boîtes ont leur plus grand côté ≤ 96. Elle n'ajoute aucune information, mais elle n'en perd presque pas.

## 3. Taille de redimensionnement

![Une vignette occupée aux cinq tailles testées](figures/etude_comparative/planche_tailles.png)

| Variante | Dim. | Accuracy (%) | F1 classe 1 (%) | C retenu | Erreurs | p McNemar vs réf. | ms/img* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **référence 96 × 96** | 4366 | **96,80** | 96,71 | 1e-05 | 96 | — | 6,03 |
| 32 × 32 | 334 | 94,77 | 94,57 | 0,001 | 157 | < 0,0001 | 0,87 |
| 48 × 48 | 910 | 94,60 | 94,38 | 0,001 | 162 | < 0,0001 | 1,25 |
| 64 × 64 | 1774 | 96,53 | 96,44 | 1e-05 | 104 | 0,3581 | 2,12 |
| 128 × 128 | 8110 | 96,47 | 96,35 | 1e-05 | 106 | 0,2116 | 9,75 |

\* Temps bruités d'environ ±30 % sur cette machine Windows (voir §9). Seuls les ordres de grandeur comptent.

**Pourquoi 96 × 96 :**
- C'est la taille du contrat d'équipe (`prepare.py`, `localization.py`, `features.py`). Elle couvre 94 % des boîtes sans réduction, donc sans perte d'information.
- 96 est divisible par 8 : HOG 8 × 8 donne une grille de 12 × 12 cellules sans bord perdu.
- 32 × 32 et 48 × 48 sont **significativement moins bons**, d'environ −2 points (p < 0,0001, résultat qui tient aussi avec Bonferroni). À 32 px, la réduction 38 × 52 → 32 × 32 détruit les contours fins (pare-brise, rétroviseurs, marquages au sol) dont HOG a besoin.

**Pourquoi pas 128 × 128 :** il n'y a aucun gain (96,47 % contre 96,80 %, p = 0,21). Le vecteur est 1,9 fois plus long (8 110 contre 4 366) et l'extraction plus lente (≈ 9,8 ms contre ≈ 6 ms). Pour 99 % des boîtes, 128 n'est qu'un agrandissement supplémentaire, donc de l'interpolation sans nouvelle information.

**Constat honnête sur 64 × 64 :** à C optimal, 64 × 64 est **statistiquement équivalent** à 96 × 96 (p = 0,36), avec 2,5 fois moins de dimensions et une extraction environ 3 fois plus rapide. 96 × 96 n'est donc pas meilleur que 64 × 64 en précision. Il se justifie par le contrat déjà partagé et par la marge de détail qu'il garde. Une réduction interne à 64 reste une optimisation possible (§10).

## 4. Régions : boîte englobante, polygone ou padding

![Vignette occupée : boîte complète, masque ellipse, masque losange](figures/etude_comparative/planche_masques.png)

| Variante | Dim. | Accuracy (%) | F1 classe 1 (%) | C retenu | Erreurs | p McNemar vs réf. | ms/img* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **référence : boîte étirée en 96 × 96** | 4366 | 96,80 | 96,71 | 1e-05 | 96 | — | 6,03 |
| masque ellipse (proxy polygone) | 4366 | **98,20** | 98,17 | 1e-05 | 54 | < 0,0001 | 6,27 |
| masque losange (proxy polygone) | 4366 | 97,97 | 97,93 | 0,0001 | 61 | 0,0003 | 5,10 |
| padding (ratio conservé) | 4366 | 97,73 | 97,69 | 1e-05 | 68 | 0,0008 | 4,67 |

**Pourquoi des boîtes englobantes rectangulaires.** C'est un choix imposé par les données et l'outillage, pas un choix de performance :
1. Les annotations disponibles sont des boîtes COCO `[x, y, w, h]` alignées sur les axes. Aucun polygone de place n'existe dans nos données : un polygone imposerait d'annoter à la main chaque place.
2. HOG et LBP travaillent sur une grille rectangulaire de pixels. Même avec un polygone, `localization.py` découpe le **rectangle englobant**, sans masque ni redressement (`docs/localisation.md`).
3. Le schéma `localization.py` accepte déjà les polygones. Le passage reste donc possible plus tard, sans changer l'interface.

**Ce que montrent les mesures.** Masquer les coins de la boîte améliore **significativement** le résultat, de +1,2 à +1,4 point, et ces gains tiennent avec Bonferroni. La planche le montre : dans la boîte d'une place occupée, la voiture blanche voisine déborde sur le bord droit, et l'ellipse comme le losange en rognent une grande partie. Sur la planche des filtres (§5), la vignette **libre** contient elle aussi un véhicule sombre voisin à droite, une zone texturée (buisson ou végétation) et une carrosserie claire dans le coin inférieur gauche. Ce contexte parasite est exactement ce qu'un polygone, ou un masque, éliminerait. **La boîte englobante reste donc un compromis de disponibilité, pas l'optimum mesuré.**

### Contrôle du biais géométrique (padding)

Le padding conserve le ratio h/w de la boîte. Son gain pourrait donc venir d'un raccourci : « la forme de la boîte trahit la classe ». Source : `biais_geometrique.json`, Train → Validation.

| Contrôle | Accuracy Validation |
|---|---:|
| Forme seule `(bbox_w, bbox_h, h/w)`, `LinearSVC` (C = 0,1, borne haute de la grille) | 54,00 % |
| Forme seule, `HistGradientBoosting` (non linéaire) | 64,30 % |
| HOG + LBP référence | 96,80 % |
| HOG + LBP + 3 nombres géométriques | 96,80 % (**+0,00 point**) |

La forme seule porte un signal faible : 54 % en linéaire, proche du hasard, et 64 % en non linéaire. Surtout, donner explicitement la géométrie au SVM n'apporte **rien**. Le gain du padding (+0,93 point) ne s'explique donc pas par un raccourci de forme. Il vient plus vraisemblablement de l'**apparence non déformée** : une voiture n'est pas étirée artificiellement par le passage au carré.

### Décalage de distribution avec les régions fixes de la démonstration

| | `w` médiane | `h` médiane | ratio h/w médian | ratio h/w p5 – p95 |
|---|---:|---:|---:|---:|
| 15 000 boîtes COCO (Train + Validation) | 38,0 px | 51,5 px | **1,509** | 0,855 – 2,275 |
| 100 régions de `configs/parking_auto.json` | 23,0 px | 46,5 px | **1,944** | 1,500 – 2,401 |

Les régions fixes sont nettement **plus étroites** et plus allongées que les crops d'entraînement. C'est la preuve chiffrée du risque de décalage de distribution signalé dans le dossier de transmission (p. 6, 13 et 15) et dans `docs/localisation.md`. Après étirement en 96 × 96, une région de 23 × 46 px est déformée bien plus que la vignette d'entraînement typique. Avec padding, elle occuperait une bande plus étroite que la plupart des exemples d'entraînement. Toute amélioration de cadrage (masque, padding) devra donc être **validée sur des crops issus des régions fixes**, pas seulement sur les crops COCO.

## 5. Filtres vus en cours

![Filtres appliqués à une vignette libre (haut) et occupée (bas)](figures/etude_comparative/planche_filtres.png)

### Sur images propres (données PKLot telles quelles)

| Variante | Dim. | Accuracy (%) | F1 classe 1 (%) | C retenu | Erreurs | p McNemar vs réf. | ms/img* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **référence sans filtre** | 4366 | 96,80 | 96,71 | 1e-05 | 96 | — | 6,03 |
| gaussien 3 × 3 | 4366 | 97,00 | 96,93 | 1e-05 | 90 | 0,3075 | 6,83 |
| gaussien 5 × 5 | 4366 | 96,97 | 96,90 | 1e-05 | 91 | 0,5224 | 6,71 |
| médian 3 × 3 | 4366 | 96,70 | 96,61 | 1e-05 | 99 | 0,6636 | 6,57 |
| médian 5 × 5 | 4366 | 96,47 | 96,37 | 0,0001 | 106 | 0,2678 | 6,79 |
| moyenneur 3 × 3 | 4366 | 96,97 | 96,90 | 1e-05 | 91 | 0,4869 | 7,44 |
| sharpening (noyau 5 / −1) | 4366 | 96,20 | 96,06 | 0,0001 | 114 | 0,0630 | 6,82 |
| unsharp masking | 4366 | 96,90 | 96,81 | 1e-05 | 93 | 0,6291 | 7,30 |
| égalisation d'histogramme | 4366 | 96,73 | 96,65 | 0,0001 | 98 | 0,9142 | 6,16 |

**Aucun filtre n'améliore significativement le résultat sur images propres** (toutes les p sont ≥ 0,06). Le meilleur, gaussien 3 × 3, gagne +0,20 point (p = 0,31), et le sharpening est le plus pénalisant (−0,60 point, p = 0,063). Trois raisons l'expliquent :
- Les vignettes sont des **agrandissements** d'environ 38 × 52 px vers 96 × 96 : l'interpolation a déjà lissé l'image, et un filtre passe-bas supplémentaire n'enlève presque rien.
- HOG intègre son propre lissage : histogrammes sur des cellules 8 × 8, normalisation par blocs `L2-Hys` et compression gamma (`transform_sqrt`). Dalal et Triggs (2005) ont d'ailleurs observé qu'un lissage gaussien avant le calcul des gradients dégrade HOG.
- Visuellement (planche), l'égalisation **sature** les zones claires (carrosserie blanche, végétation), et le sharpening ajoute un **grain** qui crée de faux gradients et de faux motifs LBP.

### Sur images bruitées (robustesse)

| Variante | Propre (%) | Gaussien σ = 15 (%) | p vs réf. | Poivre et sel 5 % (%) | p vs réf. |
|---|---:|---:|---:|---:|---:|
| **référence sans filtre** | 96,80 | 90,10 | — | 75,77 | — |
| gaussien 3 × 3 | 97,00 | 92,23 | < 0,0001 | 75,53 | 0,8627 |
| gaussien 5 × 5 | 96,97 | 93,90 | < 0,0001 | 82,27 | < 0,0001 |
| médian 3 × 3 | 96,70 | 94,50 | < 0,0001 | 96,43 | < 0,0001 |
| **médian 5 × 5** | 96,47 | **96,17** | < 0,0001 | **96,60** | < 0,0001 |
| moyenneur 3 × 3 | 96,97 | 94,33 | < 0,0001 | 76,63 | 0,4660 |
| sharpening | 96,20 | 54,87 | < 0,0001 | 56,60 | < 0,0001 |
| unsharp masking | 96,90 | 87,00 | < 0,0001 | 63,80 | < 0,0001 |
| égalisation | 96,73 | 58,30 | < 0,0001 | 85,57 | < 0,0001 |

Le bruit change la conclusion :
- **Sans filtre, le pipeline est fragile** : −6,7 points sous bruit gaussien et −21 points sous poivre et sel. LBP, qui compare chaque pixel à ses voisins immédiats, est très sensible au bruit impulsionnel.
- Le **médian 5 × 5** est presque insensible aux deux bruits (96,17 % et 96,60 %) et ne coûte rien de significatif sur images propres (−0,33 point, p = 0,27). C'est le filtre adapté au bruit impulsionnel, comme vu en cours.
- Le gaussien et le moyenneur aident contre le bruit gaussien, mais pas contre le poivre et sel.
- Le **sharpening, l'unsharp masking et l'égalisation s'effondrent**, de 54,87 % à 87,00 % selon le cas : ils amplifient le bruit au lieu de le réduire.

**Décision.** L'absence de filtre est justifiée **pour les images PKLot actuelles**, qui sont propres. Le sharpening et l'égalisation sont à exclure dans tous les cas. Si la caméra de déploiement est bruitée (nuit, compression forte, capteur bas de gamme), le **médian 5 × 5** est une assurance quasi gratuite. Le bruit testé ici est synthétique (§9) : cette recommandation reste à vérifier sur des images réelles de la caméra.

## 6. Couleur ou niveaux de gris

| Variante | Dim. | Accuracy (%) | F1 classe 1 (%) | C retenu | Erreurs | p McNemar vs réf. | ms/img* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **référence niveaux de gris** | 4366 | 96,80 | 96,71 | 1e-05 | 96 | — | 6,03 |
| HOG couleur (canal de gradient max) + LBP | 4366 | 96,70 | 96,60 | 1e-05 | 99 | 0,7754 | 5,26 |

La couleur n'apporte rien (p = 0,78). L'occupation se lit dans les contours et les textures, pas dans la teinte : une voiture peut avoir n'importe quelle couleur, y compris celle du bitume. Les niveaux de gris divisent par trois les données traitées par pixel. Le temps mesuré ici, plus faible pour la couleur, illustre seulement le bruit de mesure (§9) : HOG couleur fait strictement plus de calculs.

## 7. Descripteurs et paramètres

| Variante | Dim. | Accuracy (%) | F1 classe 1 (%) | C retenu | Erreurs | p McNemar vs réf. | ms/img* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **référence HOG 8 × 8 + LBP (8, 1)** | 4366 | 96,80 | 96,71 | 1e-05 | 96 | — | 6,03 |
| HOG seul | 4356 | 96,67 | 96,57 | 1e-05 | 100 | 0,2891 | 2,99 |
| LBP seul | 10 | 86,97 | 86,79 | 0,01 | 391 | < 0,0001 | 1,60 |
| HOG cellule 12 × 12 | 1774 | 97,03 | 96,96 | 1e-05 | 89 | 0,3817 | 3,33 |
| HOG cellule 16 × 16 | 910 | 95,00 | 94,77 | 0,0001 | 150 | < 0,0001 | 2,87 |
| LBP P = 16, R = 2 | 4374 | 96,83 | 96,75 | 1e-05 | 95 | 1,0000 | 5,82 |
| LBP P = 24, R = 3 | 4382 | 96,87 | 96,79 | 1e-05 | 94 | 0,7266 | 7,13 |

- **HOG porte l'essentiel** : seul, il atteint 96,67 %. **LBP seul est insuffisant** (86,97 %, −9,8 points) : un histogramme global de 10 valeurs perd toute information spatiale.
- **HOG + LBP** gagne +0,13 point sur HOG seul. L'écart n'est pas significatif (p = 0,29), mais LBP ne coûte que 10 dimensions (0,2 % du vecteur). Il apporte une information de texture complémentaire des contours. La sélection indépendante de Malak retient aussi `hog_lbp` ([RESULTATS_MALAK.md](RESULTATS_MALAK.md)).
- **Cellule HOG 8 × 8** : 16 × 16 est significativement moins bon (−1,8 point, p < 0,0001), car trop grossier pour une place de 38 px de large. 12 × 12 est équivalent (p = 0,38) avec 2,5 fois moins de dimensions. C'est une option d'allègement, pas un gain de précision.
- **LBP (8, 1)** : les voisinages plus larges (16, 2) et (24, 3) sont équivalents (p ≥ 0,73) et plus lents. Le plus simple est conservé.

## 8. Combinaisons

| Variante | Dim. | Accuracy (%) | F1 classe 1 (%) | C retenu | Erreurs | p McNemar vs réf. | ms/img* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **référence** | 4366 | 96,80 | 96,71 | 1e-05 | 96 | — | 6,03 |
| 64 + padding | 1774 | 97,23 | 97,16 | 0,0001 | 83 | 0,2459 | 2,05 |
| 64 + padding + médian 5 | 1774 | 97,03 | 96,96 | 0,0001 | 89 | 0,5946 | 2,10 |

| Robustesse | Propre (%) | Gaussien σ = 15 (%) | Poivre et sel 5 % (%) |
|---|---:|---:|---:|
| référence | 96,80 | 90,10 | 75,77 |
| 64 + padding | 97,23 | 97,47 | 90,10 |
| 64 + padding + médian 5 | 97,03 | 97,17 | **98,00** |

Sur images propres, aucune combinaison n'est significativement meilleure que la référence (p ≥ 0,24). Les gains ne s'additionnent pas : le padding seul (+0,93 point, p = 0,0008) fait mieux que « 64 + padding ». En revanche, « 64 + padding + médian 5 » fait jeu égal avec la référence sur images propres. Il est aussi nettement plus robuste au bruit (97,17 % et 98,00 %), avec un vecteur 2,5 fois plus court et une extraction environ 3 fois plus rapide. La réduction à 64 agit elle-même comme un passe-bas, d'où la bonne tenue au bruit gaussien.

## 9. Limites et précautions

- **Validation optimiste.** Le C est choisi sur Validation, et l'accuracy est rapportée sur cette même Validation. Le biais est le même pour toutes les variantes, donc la comparaison reste juste, mais les niveaux absolus sont optimistes. L'estimation non biaisée est celle du Test de Malak.
- **Comparaisons multiples.** 24 tests de McNemar : environ un faux positif est attendu au seuil de 0,05. Les conclusions fortes (32, 48, ellipse, losange, padding, LBP seul, cellule 16) tiennent au seuil de Bonferroni (0,0021).
- **128 × 128 est un sur-échantillonnage** des vignettes 96 × 96 déjà enregistrées, et 32, 48 et 64 en sont des réductions. Ce ne sont pas des crops natifs PKLot : le dataset d'origine n'est pas disponible sur ce poste.
- **Ellipse et losange sont des proxys géométriques** fixes, identiques pour toutes les vignettes. Ce ne sont pas des polygones orientés réels propres à chaque place.
- **Le bruit est synthétique** (gaussien σ = 15, poivre et sel 5 %). Il ne reproduit pas le bruit réel des caméras PKLot (compression JPEG, nuit, pluie, reflets).
- **`LinearSVC` est un banc d'essai commun**, pas le modèle final gelé.
- **Décalage de distribution.** Les crops COCO de Train (ratio médian 1,51, largeur médiane 38 px) diffèrent des régions fixes de `parking_auto.json` (ratio 1,94, largeur 23 px). Les 16 paires de régions fixes avec IoU ≥ 0,15 (`docs/LIVRAISON_EQUIPE.md`) et la corrélation de scène entre splits (même caméra, journées voisines) limitent aussi la généralisation.
- **Temps d'extraction bruités** d'environ ±30 % (machine Windows partagée), malgré la chauffe et le minimum de 5 passes. Par exemple, HOG couleur est mesuré plus rapide que HOG en niveaux de gris, ce qui est impossible. Seuls les écarts d'ordre de grandeur sont interprétables : 32 → 0,9 ms, 64 → 2,1 ms, 96 → environ 6 ms, 128 → 9,8 ms.
- **Bornes de C.** Aucune variante de l'étude n'a son C sur une borne de la grille élargie. Seul le contrôle « forme seule » (linéaire) retient C = 0,1, borne haute. Ce n'est pas gênant : avec 3 variables, le modèle est déjà très peu contraint, et le modèle non linéaire (64,3 %) borne le signal disponible.
- **Planches visuelles** : une vignette par classe, illustrative et non statistique.

## 10. Décision et recommandations

| Choix | Décision | Justification mesurée |
|---|---|---|
| Taille 96 × 96 | **Garder** (contrat d'équipe) | ≥ 32 et 48 (p < 0,0001), = 64 et 128 (p ≥ 0,21) ; 128 coûte 1,9 fois plus de dimensions pour rien |
| Boîte englobante | **Garder pour l'instant** (seules annotations disponibles) | mais un masque elliptique gagne +1,4 point (p < 0,0001) |
| Pas de filtre | **Garder** sur images propres | aucun filtre significatif (p ≥ 0,06) ; sharpening et égalisation à proscrire |
| Niveaux de gris | **Garder** | couleur = gris (p = 0,78) |
| HOG + LBP | **Garder** | HOG seul équivalent ; LBP seul −9,8 points ; LBP coûte 10 dimensions |
| HOG 8 × 8, LBP (8, 1) | **Garder** | 16 × 16 −1,8 point ; 12 × 12 et LBP plus larges équivalents |

**Pistes pour Malak et l'équipe.** Aucune n'est appliquée : chacune modifierait la configuration par défaut de `features.py` et demande un accord explicite de l'équipe. Toutes restent compatibles avec l'entrée `(96, 96, 3)` BGR `uint8`, puisque le traitement se ferait **à l'intérieur** de `extract_features` :
1. **Masque elliptique** après passage en niveaux de gris, avec LBP calculé dans le masque : meilleur gain mesuré (98,20 %). À revalider sur des crops issus des régions fixes.
2. **Médian 5 × 5**, si la caméra cible est bruitée : assurance robustesse sans coût significatif sur images propres.
3. **Réduction interne à 64 × 64** ou **cellules HOG 12 × 12** : même précision avec 2,5 fois moins de dimensions, pour un modèle plus léger et plus rapide.
4. Toute nouvelle option doit être ajoutée comme **nouveau mode** (les modes `hog`, `lbp` et `hog_lbp` restent inchangés), comparée sur Validation avec le protocole de Malak, puis réévaluée **une seule fois** sur Test après gel.
