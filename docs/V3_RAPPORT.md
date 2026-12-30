# SmartParking V3 — rapport technique (256 régions)

Tous les chiffres de ce document sont lus dans des fichiers produits par le code du dépôt :
`docs/figures/v3/experiences_v3.json` (Phase 3), `annotations/v3/geometrie_auto/audit_rapport.json` (géométrie),
`models/v3/model_info.json` (modèle gelé), `docs/figures/v3/evaluation_test.json` (Test),
`artifacts/demo_v3/scenario.json` (démonstration ; dossier `artifacts/` non versionné, régénéré par
`python -m smartparking.demo_v3 scenario`).
**Le Test n'a été lu qu'une fois**, après le gel du modèle, pour l'évaluation finale unique V1/V2/V3 : voir `docs/V3_EVALUATION_TEST.md`. Rien n'a été modifié après cette lecture.

V1 (`models/svm_pipeline.joblib`) et V2 (`models/v2/`) sont inchangées et servent de références.

---

## 1. Le problème : 256 régions, mais seulement 100 places étiquetées

| Places | Géométrie | États libre / occupée |
|---|---|---|
| P001–P100 | XML PKLot officiels (polygones), table `annotations/v3/correspondance_p001_p100_xml.csv` | XML officiels |
| P101–P256 | 156 polygones candidats dessinés à partir de l'image de référence, **jamais revus par un humain** | **aucune annotation n'existe** (ni XML, ni COCO) |

**Vocabulaire** : « 256 places » désigne ici 256 **régions géométriques recensées**, pas 256 places physiques
confirmées. Le nombre réel de places du parking n'est pas établi (voir §9, limite 8).

La revue humaine A/B des 156 géométries a été abandonnée par décision de l'équipe. Il fallait donc une méthode
**automatique** qui exploite les 256 régions sans présenter comme fiable ce qui ne l'est pas.

## 2. Solutions étudiées pour P101–P256

| Solution | Applicable avec nos données ? | Avantages | Limites | Décision |
|---|---|---|---|---|
| A. Utiliser les candidates telles quelles | oui | simple | aucune garantie de position ; erreurs silencieuses | ❌ insuffisant seul |
| B. Contrôles géométriques automatiques (hors image, chevauchements, place jamais occupée sur 800 images) | oui | détecte les erreurs grossières, sans étiquette | ne voit pas un décalage d'un quart de place | ✅ retenue |
| C. Signal « fond vide » (écart à un parking vide médian, calculé sur des images d'aube Train) | oui | indépendant du SVM ; AUC **0,997** sur les places XML Validation | sensible aux ombres et à la végétation | ✅ retenue (contrôle et incertitude) |
| D. Cohérence temporelle (les deux moitiés d'une vraie place changent ensemble au fil des 800 images) | oui | détecte une place à cheval sur deux places | seuil calibré sur XML ; décalages faibles peu visibles | ✅ retenue (contrôle) |
| E. Correction automatique par recherche du meilleur décalage | testée | peut recaler une place grossièrement fausse | **non fiable** : même partant de la position exacte, la recherche ne retrouve la vraie place (IoU ≥ 0,7) que dans 44 à 56 % des cas | ⚠️ limitée : correction gardée seulement si la cohérence Validation progresse ; 2 places concernées |
| F. Détection des marquages au sol (lignes blanches) | non | — | marquages peu visibles, voitures dessus, perspective forte | ❌ écartée |
| G. Retrouver les états dans XML / COCO | non | — | vérifié : XML et COCO ne couvrent que les 100 places | ❌ impossible |
| H. Pseudo-étiquetage des places estimées (SVM **et** fond vide d'accord) | oui | ajoute des exemples des petites places lointaines | circularité : les étiquettes viennent du modèle | ✅ étudiée, adoptée selon une règle fixée à l'avance (§5) |
| I. Contrôle de fiabilité fonctionnelle par place (accord SVM / fond vide comparé aux places vérifiées) | oui | écarte les places dont le comportement est anormal, place par place | indicateur, pas une exactitude | ✅ retenue (§4.3) |

**Méthode recommandée et appliquée** : B + C + D, plus I au moment du gel. E n'est utilisée que dans un cadre
très restreint, et H selon une règle d'adoption écrite avant tout calcul. Chaque place reçoit un statut
explicite, jamais supprimé en silence :

- **vérifiée** : géométrie et états XML officiels (P001–P100) ;
- **estimée** : géométrie automatique ayant passé tous les contrôles ; classée, mais sa précision n'est **pas mesurable** sans vérité terrain ;
- **non fiable** : géométrie ou comportement rejetés ; affichée en gris, jamais classée, avec son motif.

## 3. Données (Train / Validation uniquement)

- Images PKLot originales 1280×720 (caméra PUCPR), licence CC BY 4.0 (Almeida et al., 2015).
- Sélections : **141 images Train** (21 dates) et **50 images Validation** (7 dates), découpage par date (`annotations/v3/`).
- Vignettes P001–P100 : **14 097 Train** (7 277 occupées) et **5 000 Validation** (1 982 occupées). Un état XML absent exclut la vignette ; il n'est jamais transformé en « libre ».

## 4. Géométrie des 256 régions

### 4.1 Contrôle automatique (`smartparking/geometrie_v3.py`)

| Mesure | Valeur |
|---|---|
| Seuil d'occupation du signal « fond vide » (Train) | 0,177 |
| AUC du signal sur les places XML (Validation) | 0,997 |
| Seuil de cohérence temporelle (5e centile des places XML) | 0,810 |
| Résultat | 100 vérifiées, 139 estimées, 17 non fiables, 2 corrections retenues (P243, P250) |

Test du contrôle sur des polygones XML **volontairement décalés** (`recuperation_decalages_xml`) :

| Décalage | Accepté comme « estimé » | Position retrouvée à 0,15 largeur près |
|---|---|---|
| aucun | 95 % | 100 % (aucune correction) |
| ¼ largeur | 94 % | 18 % |
| ½ largeur | 99 % | 26 % |
| ¼ hauteur | 94 % | 10 % |
| 0,4 hauteur | 93 % | 53 % |

**Conclusion honnête** : le contrôle écarte les erreurs grossières (place à cheval, herbe, place jamais occupée,
chevauchements) mais **ne détecte pas un décalage d'un quart de place**, et la recherche ne sait pas retrouver la
position exacte. Une place « estimée » peut donc être légèrement décalée ; c'est visible sur la rangée du fond
(P106–P111, polygones un peu bas, sur l'allée).

### 4.2 Effet d'un décalage sur la classification (indicateur mesurable)

Exactitude Validation sur P001–P100 quand on décale volontairement les polygones XML (`robustesse_geometrique_valid`) :

| Polygones | Exactitude |
|---|---|
| exacts | 99,82 % |
| décalés de ¼ largeur | 96,16 % |
| décalés de ¼ hauteur | 90,48 % |
| décalés de ½ hauteur | 77,50 % |

C'est le seul ordre de grandeur défendable pour les places estimées : **entre ~90 et ~96 %** si leur décalage
est de l'ordre d'un quart de place. Ce n'est **pas** une mesure de leur exactitude réelle.

### 4.3 Fiabilité fonctionnelle (au gel du modèle)

Règle fixée avant calcul : pour chaque place, taux d'accord entre la décision du SVM et le signal « fond vide »
sur les 141 images Train. Référence = places vérifiées, avec les scores **hors pli** de la Phase 3. Une place
estimée sous le **5e centile des places vérifiées (95,7 %)** devient non fiable.

- 33 places estimées désactivées (P101–P105, P114, P123, P125, P136, P137, P139, P140, P144–P146, P148, P151,
  P152, P155, P157, P161, P162, P176, P195, P202, P208, P220, P222, P223, P228, P250, P254, P255), motif enregistré.
- Périmètre final : **100 vérifiées, 106 estimées, 50 non fiables** (17 géométriques + 33 fonctionnelles).
- Sur Validation, l'accord des 106 régions estimées actives va de 88 % (minimum) à 96 % (médiane).

## 5. Phase 3 — choix de la méthode (Train → Validation)

Protocole écrit avant les résultats (`smartparking/experiences_v3.py`) : validation croisée
`StratifiedGroupKFold(5)` groupée par date sur Train, graine 20261225 ; C choisi sur la moyenne des plis
(F1 macro) ; variante finale = meilleure F1 macro Validation, puis, parmi les variantes non significativement
différentes (McNemar exact, p ≥ 0,05), la plus simple. Toutes les C convergent ; aucune C ne tombe en bord de grille.

| Variante | Résolution | Découpage | Masque | Descripteur | C | F1 CV (Train) | Exactitude Valid (seuil 0) | Erreurs Valid (FP/FN) | p McNemar vs meilleure |
|---|---|---|---|---|---|---|---|---|---|
| **hog_lbp_ellipse_1280** | 1280 | rectangle | ellipse | HOG+LBP | 1e-4 | 0,9963 | **99,84 %** | 6 / 2 | — |
| hog_lbp_redresse_ellipse_1280 | 1280 | redressé | ellipse | HOG+LBP | 1e-4 | 0,9962 | 99,80 % | 6 / 4 | 0,63 |
| hog_lbp_redresse_ellipse_640 | 640 | redressé | ellipse | HOG+LBP | 1e-4 | 0,9965 | 99,80 % | 8 / 2 | 0,69 |
| hog_lbp_ellipse_640 | 640 | rectangle | ellipse | HOG+LBP | 1e-4 | 0,9966 | 99,78 % | 8 / 3 | 0,25 |
| hog_lbp_fond_1280 | 1280 | rectangle | — | HOG+LBP+fond | 1e-4 | 0,9961 | 99,66 % | 12 / 5 | 0,004 |
| hog_1280 | 1280 | rectangle | — | HOG | 1e-4 | 0,9955 | 99,58 % | 13 / 8 | 0,0002 |
| hog_lbp_1280 | 1280 | rectangle | — | HOG+LBP | 1e-4 | 0,9957 | 99,56 % | 15 / 7 | 0,0001 |
| hog_lbp_640 | 640 | rectangle | — | HOG+LBP | 1e-4 | 0,9955 | 99,50 % | 21 / 4 | 0,0002 |
| hog_640 | 640 | rectangle | — | HOG | 1e-4 | 0,9954 | 99,48 % | 21 / 5 | 0,0001 |
| hog_lbp_redresse_1280 | 1280 | redressé | — | HOG+LBP | 1e-4 | 0,9956 | 99,48 % | 19 / 7 | 0,0001 |
| hog_lbp_redresse_640 | 640 | redressé | — | HOG+LBP | 1e-4 | 0,9955 | 99,30 % | 28 / 7 | < 0,0001 |
| fond_1280 | 1280 | — | — | fond vide seul (8) | 1e-1 | 0,9855 | 98,44 % | 69 / 9 | < 0,0001 |
| lbp_640 | 640 | rectangle | — | LBP seul (10) | 1e-3 | 0,9574 | 96,06 % | 138 / 59 | < 0,0001 |
| lbp_1280 | 1280 | rectangle | — | LBP seul (10) | 1e-3 | 0,9558 | 95,90 % | 132 / 73 | < 0,0001 |

Les exactitudes du tableau sont mesurées au seuil 0 du SVM, comme pour toutes les variantes. Au seuil retenu
ensuite (−0,15, voir ci-dessous), la variante choisie donne 99,82 % sur Validation (8 FP / 1 FN) : c'est le
« modèle de base » du §6.

Ce qu'il faut retenir :

- **Masque elliptique** : c'est le facteur décisif. Il supprime les coins du rectangle, où débordent les voitures voisines (de −15 à −6 faux positifs).
- **1280 contre 640** : les variantes avec ellipse ne sont pas significativement différentes (p = 0,25). On garde 1280 parce que c'est la meilleure F1 Validation et, selon la règle écrite à l'avance, la variante la plus simple (pas de rééchantillonnage) ; c'est aussi la résolution native de la caméra (pas d'étirement 640×640).
- **HOG contre LBP** : HOG porte presque toute l'information (99,58 % seul). LBP seul (10 nombres) ne suffit pas (95,9 %), mais il complète HOG.
- **Redressement de perspective** : sans gain significatif, et il dépend d'une géométrie exacte des 4 coins, qu'on n'a pas pour P101+.
- **Seuil et marge** : choisis sur les scores hors pli de Train : seuil −0,15, marge 0. L'objectif de 99,5 % d'exactitude sur les décisions est atteint sans zone d'incertitude pour P001–P100. L'incertitude vient donc du désaccord avec le signal « fond vide » sur les places estimées.

## 6. Modèle V3 gelé (`smartparking/entrainement_v3.py`)

| Élément | Valeur |
|---|---|
| Variante | hog_lbp_ellipse_1280, 4 366 dimensions, StandardScaler + LinearSVC, C = 1e-4, graine 20261225 |
| Entraînement | 14 097 vignettes Train P001–P100 + 14 665 pseudo-étiquettes (voir ci-dessous) |
| Validation P001–P100 (au seuil) | exactitude **99,76 %**, F1 macro 0,9975, matrice [[3006, 12], [0, 1982]] |
| Accord SVM / fond vide sur P001–P100 Validation | 98,5 % ; exactitude 99,96 % quand ils s'accordent, 90,7 % quand ils divergent |
| Date du gel | 2026-12-26 09:49 UTC ; empreintes SHA-256 du modèle, du fond vide, de l'image de référence et de la configuration dans `model_info.json` |
| Test (évaluation unique, P001–P100, 936 images, 93 565 décisions) | exactitude **99,73 %** [IC 95 % par date : 99,58 ; 99,86], F1 macro 0,9973, matrice [[49433, 235], [16, 43881]] — voir `docs/V3_EVALUATION_TEST.md` |

**Pseudo-étiquetage** (règle d'adoption fixée à l'avance) :
- 14 665 vignettes de places estimées sur Train, celles où le SVM et le fond vide s'accordent, soit 98,1 % de toutes les vignettes de places estimées.
- Effet sur Validation P001–P100 : 99,82 % → 99,76 %, une différence **non significative** (McNemar p = 0,45).
- Effet sur les places estimées : la part d'incertaines baisse de 3,79 % à 3,36 %.
- Les deux conditions de la règle sont remplies : modèle augmenté adopté.

**Mise en garde** : ces étiquettes viennent du modèle et du signal ; l'accord mesuré sur les places estimées
n'est pas indépendant de ces sources. Le seuil −0,15 a été choisi sur le modèle de base ; il est appliqué au
modèle augmenté sans réajustement (4 faux positifs de plus sur Validation).

### Contrôle de cadrage V3

Le contrôle de cadrage utilisé au premier gel, de type V2, refusait **37 % des images Train de la bonne caméra**
(52 sur 141 avec la meilleure option de masque ; aube, pluie, soir). Source : `model_info.json` du premier gel,
archivé hors du dépôt (`Datasets/PKLot/archives_gel_v3/gel_1_cadrage_v2/`).
Le contrôle V3 cherche les points ORB en 1280×720 après égalisation CLAHE, avec un masque qui exclut les
256 régions et les seuils V2 transposés à l'échelle 1280. Il a été choisi sur Train seulement.

| | Acceptées | Dérive corrigée (médiane / max) |
|---|---|---|
| Train (141 images) | 135 (95,7 %) | 1,7 / 9,4 px |
| Validation (50 images) | 49 (98 %) | 2,9 / 13,5 px |
| Caméras déplacées synthétiques (translation 50 px, 30 px, rotation 3°, zoom ×2 ; 10 images chacune) | **0 sur 40** (toutes refusées) | — |

Un premier gel, fait avec l'ancien contrôle, a été archivé hors du dépôt (`Datasets/PKLot/archives_gel_v3/`)
puis refait. Aucune donnée Test n'avait été lue entre les deux.

### Qualité d'image (seuils calibrés)

- **Avertissement** sous le 1er centile des images Train : luminosité 80, contraste 21,2, netteté 96,7.
- **Refus** au niveau de dégradation où l'exactitude Validation perd plus de 2 points :
  - netteté < 6,4 (flou gaussien σ ≈ 4 : 96,7 %) ;
  - contraste < 18,4 (contraste × 0,4 : 95,7 %).
- **Assombrissement** : même à ×0,12, l'exactitude reste à 99,0 %. Aucun refus n'est donc justifié ; on avertit seulement.

## 7. Pipeline d'inférence (`smartparking/pipeline_v3.py`)

```mermaid
flowchart LR
    A[Image JPG/PNG] --> B{Format<br/>16:9 ou 640×640}
    B -- non --> R1[Refus : format]
    B -- oui --> C[Redimension 1280×720]
    C --> D{Qualité<br/>netteté, contraste}
    D -- trop faible --> R2[Refus : qualité]
    D -- ok / avertissement --> E{Cadrage ORB + CLAHE<br/>zones statiques}
    E -- non vérifiable / déplacée --> R3[Refus : cadrage<br/>aucune prédiction]
    E -- accepté --> F[Recalage affine]
    F --> G[256 régions<br/>vérifiées / estimées / non fiables]
    G --> H[Vignettes 96×96<br/>masque elliptique]
    H --> I[HOG + LBP<br/>4 366 valeurs]
    I --> J[StandardScaler + LinearSVC]
    J --> K{Place estimée ?<br/>accord avec fond vide}
    K --> L[Libre / Occupée / Incertaine]
    L --> M[Bilan, taux d'occupation, image annotée]
```

Aucune annotation n'est lue à l'inférence. Une image refusée ne produit **aucune** prédiction, sauf en
« mode diagnostic », explicite, qui est signalé en rouge.

## 8. Démonstration (`python -m smartparking.demo_v3 scenario`)

Images réelles = dates Validation, **hors de toute sélection** (jamais vues à l'entraînement ni pendant les choix).
Contrôle XML sur leurs 100 places vérifiées :

| Image | Libres / Occupées / Incertaines / Non analysées | P001–P100 vs XML | Temps |
|---|---|---|---|
| 01 presque vide (15/10 07:00) | 183 / 9 / 14 / 50 | 98 correctes, 2 erreurs | 1,9 s |
| 02 partiel (20/09 12:04) | 90 / 113 / 3 / 50 | 99 correctes, 1 erreur | 2,0 s |
| 03 chargé (17/10 07:59) | 17 / 184 / 5 / 50 | 100 correctes | 2,0 s |
| 04 pluie (26/10 07:44) | 80 / 124 / 2 / 50 | 99 correctes, 1 erreur | 2,0 s |
| 05 soir (28/10 18:02) | 205 / 1 / 0 / 50 | 100 correctes | 1,9 s |
| 06 export 640×640 (synthétique) | 91 / 112 / 3 / 50 | — | 1,8 s |
| 07 flou σ 6 | refus qualité (netteté 5,4 < 6,4) | — | 0,01 s |
| 08 très sombre | refus qualité (contraste 9,2 < 18,4) | — | 0,02 s |
| 09 caméra déplacée | refus cadrage | — | 0,8 s |
| 10 autre vue | refus cadrage | — | 0,4 s |
| 11 portrait | refus format | — | 0 s |

Bilan sur les places vérifiées des images réelles : **496 correctes sur 500**. Les 4 erreurs sont des faux
positifs (P070, P077, P048, P026), dont 3 ont un score à moins de 0,1 du seuil. Le résultat est déterministe
sur 3 passages. Mémoire de pointe : 394 Mo. Répartition du temps : cadrage ≈ 0,65 s, descripteurs ≈ 1 s,
SVM < 0,01 s.

## 9. Limites (à dire au jury)

1. **Places estimées** : aucune vérité terrain. Leur exactitude n'est pas mesurée ; l'indicateur de §4.2 donne seulement un ordre de grandeur (≈ 90 à 96 % pour un décalage d'un quart de place). Elles sont affichées en pointillés.
2. **50 régions non analysées sur 256**, toujours affichées en gris avec leur motif.
3. **Circularité du pseudo-étiquetage et du contrôle fonctionnel** : les deux utilisent le SVM et le signal « fond vide ».
4. **Test évalué une seule fois, mais pas vierge.** Il avait déjà servi à évaluer V1 et V2 : il n'est donc pas totalement neuf dans l'histoire du projet. De plus, les jours consécutifs (ex. Validation 17/09, Test 18/09) peuvent partager des voitures garées la nuit. Point faible mesuré : les fins d'après-midi (99,31 % après 16 h). Détails dans `docs/V3_EVALUATION_TEST.md` §9.
5. **Une seule caméra** : le système ne s'applique qu'au cadrage de référence ; toute autre vue est refusée.
6. **Biais de seuil** : sur Validation comme en démo, les erreurs sont surtout des faux positifs proches du seuil. On ne réajuste pas le seuil après coup.
7. **Temps** : environ 2 s par image sur ce portable (CPU), suffisant pour une caméra fixe, pas pour de la vidéo.
8. **Régions recensées ≠ places physiques.** La configuration V3 recense 256 régions géométriques candidates :
   100 places vérifiées (polygones XML officiels), 106 régions estimées analysées et 50 régions non analysées.
   Ce nombre n'est pas celui des places physiques du parking, qui n'est pas établi. Au moins 4 régions non
   analysées sont des doublons visuellement confirmés d'une autre région (P239, P245, P248 et P244, doublons de
   P029, P048, P071 et P243). Trois autres paires de régions non analysées se chevauchent (P112/P113, P193/P194,
   P206/P207) sans qu'on puisse dire s'il s'agit d'une ou de deux places. Les compteurs de l'application ne portent
   que sur les 206 régions analysées ; aucun doublon n'est compté deux fois.
9. **Découpage par rectangle englobant.** Il a été choisi en Phase 3 sur P001–P100 (places grandes et presque
   droites). Il est mal adapté aux petites régions lointaines (P126 : 35×18 px agrandis en 96×96, soit ×2,74 en
   largeur et ×5,33 en hauteur) et aux régions obliques (P241 : le polygone n'occupe qu'environ la moitié de son
   rectangle ; P246 : une voiture garée hors du polygone entre dans le rectangle).
10. **Ombre mouchetée du matin (image de démonstration 01, 15/10/2012 07:00, parking vide).** Sur les 9 régions
    classées occupées, **2 sont des faux positifs confirmés par le XML** (P070, P077) et **7 sont des faux positifs
    estimés visuellement**, sans vérité terrain (P118, P126, P127, P129, P153, P181, P217). Sur les 14
    incertaines, **8 sont probablement trop prudentes** (P119, P120, P169, P172, P173, P183, P197, P198 : SVM
    « libre », signal « parking vide » trompé) et **6 montrent le mécanisme d'incertitude qui fonctionne**
    (P124, P128, P130, P175, P180, P246 : SVM « occupée » à tort, signal « vide » juste). Cause : la lumière
    rasante à travers les arbres crée des contours que HOG confond avec une voiture, alors que l'image « parking
    vide » est construite à partir d'images d'aube sans soleil. Géométrie (recouvrement 1,000 avec le XML pour
    P070 et P077), recalage (3 décisions sur 206 changent sans lui) et qualité d'image ont été écartés. Sur
    56 images de Validation entièrement libres d'après le XML, le défaut se concentre entre 6 h et 7 h ; il est absent
    de 8 h à 16 h, et de 17 h à 19 h il reste 1 à 2 régions estimées classées occupées (P133, P120, P199). Les
    images de 6 h–7 h viennent toutes d'une seule date (15/10). Ce diagnostic a été fait avec des scripts d'exploration non
    versionnés ; il est reproductible dans l'application (image 01). **Décision : V3 conservée telle quelle**,
    aucun seuil, descripteur ni modèle modifié après le Test ; une « V3.1 » ne pourrait plus être évaluée sur un
    Test indépendant.

## 10. Reproduction

Voir `docs/V3_INSTALLATION_ET_UTILISATION.md` §4. Ordre :
1. `geometrie_v3` ;
2. `experiences_v3` (≈ 7 h, avec reprise) ;
3. `entrainement_v3` (≈ 1 h, refuse d'écraser un modèle gelé) ;
4. `demo_v3 scenario --xml-root …`.
