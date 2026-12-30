# SmartParking V3 — dossier de soutenance

Document de préparation pour la présentation devant le jury. Les chiffres viennent de `docs/V3_RAPPORT.md`.

## 1. Scénario de démonstration (≈ 8 minutes)

Avant la séance :
- double-cliquer sur `SmartParking.bat` et vérifier « SYSTÈME PRÊT » ;
- fermer les autres applications ;
- garder `artifacts/demo_v3/captures/` en secours (captures de l'application).

| # | Action | Ce qu'on montre | Phrase clé |
|---|---|---|---|
| 1 | Page d'accueil | état du modèle, 256 régions (100 vérifiées / 106 estimées / 50 non analysées), exactitude Validation | « Le système vérifie l'intégrité du modèle avant toute analyse. » |
| 2 | **03 Parking chargé** → ANALYSER | 184 occupées, taux d'occupation, temps ≈ 2 s | « Trait plein : places vérifiées ; pointillés : places estimées ; gris : non analysées. » |
| 3 | Cocher « Numéros des places », cliquer sur une place | fiche détaillée avec la vignette 96×96 et le score SVM | « Voici exactement ce que le classifieur voit. » |
| 4 | **01 Presque vide** | 183 libres ; les incertaines (jaune) | « Quand le SVM et le signal indépendant ne sont pas d'accord, on préfère dire *incertaine*. » |
| 5 | **04 Pluie** puis **05 Soir** | robustesse à la météo et à l'heure | « Le choix du modèle a été fait par date, sans jamais regarder le Test. » |
| 6 | **09 Caméra déplacée** | refus explicite, **aucun chiffre affiché** | « Mieux vaut refuser que donner un résultat faux. » |
| 7 | **07 Flou** et **08 Très sombre** | refus qualité avec la cause | « Les seuils de refus ont été mesurés, pas devinés. » |
| 8 | (option) Mode diagnostic sur 09 | cadre rouge, avertissement | « Ce mode montre pourquoi le contrôle de cadrage existe. » |
| 9 | **01 Presque vide** → **COMPARER V1 / V3** | V1 : 95 libres / 5 occupées sur 100 places ; V3 : 2 occupées sur les mêmes P001–P100 ; désaccords listés | « Même image, deux vrais pipelines. Un désaccord n'est pas une erreur : la performance se compare sur le Test commun. » |
| 10 | **02 Partiel** en mode comparaison | V1 refuse le cadrage (aucune prédiction V1), V3 accepte et recale | « Le contrôle V1 est plus strict et sans recalage ; au Test, V1 acceptait 256 images sur 936, V3 927. » |
| 11 | ENREGISTRER | PNG + rapport JSON | traçabilité |

**Statut des images de démonstration** : ce sont des images de dates Validation de V3, hors de ses sélections.
Elles n'ont fourni aucune vignette à l'entraînement de V1 (1 à 7 vignettes chacune figurent dans la Validation de
V1). Ni V1 ni V3 ne les a donc apprises ; la comparaison V1 / V3 sur ces images reste une illustration, pas une mesure.

**À propos de l'image 01 (15/10/2012 07:00, parking vide)** : V3 n'y est pas parfaite et il faut le dire
avant qu'on le remarque (voir §4). Ne pas la remplacer par une image plus flatteuse : la liste des images de
démonstration a été fixée avant les essais.

## 2. Architecture

```mermaid
flowchart TB
    subgraph Données hors dépôt
        PK[PKLot 1280×720<br/>images + XML Train/Valid]
    end
    subgraph Préparation
        SEL[annotations/v3<br/>sélections 141 / 50]
        GEO[geometrie_v3.py<br/>contrôle des 256 régions]
        EXP[experiences_v3.py<br/>Phase 3 : 14 variantes]
        GEL[entrainement_v3.py<br/>modèle gelé + calibrations]
    end
    subgraph Livrables
        CFG[configs/parking_v3_256.json]
        MOD[models/v3/<br/>pipeline + model_info + SHA-256]
    end
    subgraph Application
        PIPE[pipeline_v3.py<br/>analyse d'une image]
        APP[app_smartparking.py<br/>interface Tkinter]
    end
    PK --> SEL --> GEO --> CFG
    SEL --> EXP --> GEL --> MOD
    CFG --> GEL
    CFG --> PIPE
    MOD --> PIPE --> APP
```

Le pipeline d'inférence (format → qualité → cadrage → places → HOG/LBP → SVM → incertitude → bilan) est
détaillé dans `docs/V3_RAPPORT.md` §7.

## 3. Questions probables du jury et réponses

**Pourquoi des coordonnées fixes plutôt qu'un détecteur de voitures ?**
La caméra est fixe : les places ne bougent pas. Les coordonnées fixes donnent une réponse **par place**
(numérotée), ce qu'un détecteur de voitures ne donne pas directement. Elles sont légères (CPU, ≈ 2 s par image)
et ne demandent pas de GPU. En contrepartie, il faut vérifier que le cadrage n'a pas bougé : c'est le rôle du
contrôle ORB, qui recale les petites dérives et refuse les grands déplacements.

**Pourquoi OpenCV ?**
Bibliothèque standard de vision par ordinateur : lecture d'images, découpage et redressement des places,
détection ORB et recalage affine, flou et CLAHE. Elle est rapide, documentée et disponible sous Windows sans GPU.

**Pourquoi HOG ?**
HOG décrit la **forme** par l'orientation des contours : une voiture a des bords nets (pare-brise, toit,
carrosserie), alors qu'une place vide est surtout de l'asphalte uniforme avec des lignes. Mesuré :
HOG seul atteint 99,58 % sur Validation.

**Pourquoi LBP ?**
LBP décrit la **texture** locale (granularité de l'asphalte et reflets d'une carrosserie) et résiste aux
changements d'éclairage. Seul, il est insuffisant (95,9 %). Ajouté à HOG, il apporte un complément, et la
combinaison HOG + LBP est retenue avec le masque elliptique.

**Pourquoi un SVM linéaire ?**
- Avec 4 366 descripteurs et 14 000 exemples, un SVM linéaire est rapide (entraînement en 4 s, prédiction de 256 régions en quelques ms) et peu sujet au sur-apprentissage, grâce au réglage de C.
- Il donne un **score** : sa distance à la frontière sert à définir l'incertitude.
- Le StandardScaler est ajusté sur Train seulement, à l'intérieur d'un `Pipeline`, ce qui évite toute fuite.

**Pourquoi cette stratégie de validation ?**
- Les images d'une même journée se ressemblent : on découpe donc **par date**. Cela vaut pour le Train, la Validation et le Test, et pour les 5 plis de validation croisée (`StratifiedGroupKFold` groupé par date).
- C et le seuil se règlent sur Train (scores hors pli), la variante se choisit sur Validation, et le Test sert **une seule fois**, après le gel.
- Tout le protocole a été écrit avant de voir les résultats.

**Comment lire les métriques ?**
- **Exactitude** : part des places bien classées.
- **Précision** (occupée) : parmi les places annoncées occupées, la part qui l'est vraiment.
- **Rappel** (occupée) : parmi les places réellement occupées, la part retrouvée.
- **F1 macro** : moyenne des F1 des deux classes ; elle donne le même poids aux places libres et occupées, donc elle est moins trompeuse que l'exactitude quand une classe domine.
- **Matrice de confusion** [[VN, FP], [FN, VP]] : sur Validation [[3006, 12], [0, 1982]]. Aucune voiture manquée ; 12 places libres annoncées occupées.
- **McNemar** : teste si deux modèles se trompent différemment sur les **mêmes** vignettes. Avec p ≥ 0,05, on ne peut pas dire que l'un est meilleur.

**Et les 156 régions sans annotation ?**
- On n'invente aucune vérité. Les géométries sont contrôlées automatiquement : hors image, chevauchements, place jamais occupée, cohérence temporelle, accord avec un signal indépendant.
- 106 régions passent ces contrôles et sont classées, affichées comme « estimées » (pointillés). 50 sont écartées, avec leur motif.
- Leur exactitude n'est pas mesurable. On donne seulement un ordre de grandeur, obtenu en décalant volontairement les places vérifiées : 96 % pour un quart de largeur, 90 % pour un quart de hauteur.

**Pourquoi pas de réseau de neurones ?**
Le cahier des charges du cours porte sur les descripteurs classiques et le SVM. Le résultat atteint déjà
99,76 % en Validation et 99,73 % au Test sur les places vérifiées. Un CNN demanderait plus de calcul et ne résoudrait pas le vrai problème
restant, qui est l'absence d'étiquettes pour les places supplémentaires.

## 4. Limites à annoncer soi-même

**256 régions, pas 256 places physiques.** La configuration recense 256 régions géométriques : 100 places
vérifiées, 106 régions estimées analysées, 50 régions non analysées. Le nombre réel de places du parking n'est pas
établi : au moins 4 régions non analysées sont des doublons visuellement confirmés d'une autre région (P239, P245,
P248, P244). Les compteurs ne portent que sur les 206 régions analysées.

**Image 01 (parking vide, 15/10/2012 07:00)** — 9 « occupées » et 14 « incertaines » alors qu'aucune voiture
n'est garée sur les régions concernées :

| Groupe | Régions | Ce qu'on peut affirmer |
|---|---|---|
| Faux positifs **confirmés par le XML officiel** | P070, P077 (places vérifiées) | erreurs certaines (scores +0,23 et −0,12, proches du seuil −0,15) |
| Faux positifs **estimés visuellement**, sans vérité terrain | P118, P126, P127, P129, P153, P181, P217 | asphalte vide à l'œil ; non confirmable officiellement |
| Incertaines **probablement trop prudentes** | P119, P120, P169, P172, P173, P183, P197, P198 | le SVM dit « libre », le signal « parking vide » est trompé par la lumière |
| Incertaines où **le mécanisme a fonctionné** | P124, P128, P130, P175, P180, P246 | le SVM aurait dit « occupée » à tort ; l'incertitude a évité une fausse alerte (P246 : une voiture voisine entre dans le rectangle découpé) |

Cause identifiée : la lumière rasante du matin à travers les arbres (ombre mouchetée), qui crée des contours que
HOG confond avec une voiture, alors que l'image « parking vide » de référence est faite d'images d'aube sans
soleil. Le défaut se concentre entre 06:55 et 07:20 sur les images de Validation examinées (le soir, 1 à 2 régions
estimées restent classées occupées). Décision : V3 est
**conservée telle quelle** (aucun seuil ni modèle changé après le Test) ; sur les mêmes 100 places, V1 fait
5 fausses alertes sur cette image.

Voir aussi `docs/V3_RAPPORT.md` §9 :
- places estimées non mesurables ;
- 50 régions non analysées ;
- circularité du pseudo-étiquetage ;
- Test évalué une seule fois pour V3, mais déjà utilisé pour V1 et V2 ;
- une seule caméra ;
- erreurs surtout en faux positifs ;
- environ 2 s par image.

## 5. Résultats à afficher

**Comparaison équitable** : évaluation unique commune, mêmes 936 images Test, mêmes 93 565 étiquettes XML
P001–P100 (`docs/V3_EVALUATION_TEST.md`). IC 95 % par bootstrap groupé par date.

| Version | Exactitude Test [IC 95 %] | Voitures manquées (FN) | Fausses alertes (FP) | Images acceptées par le cadrage |
|---|---|---|---|---|
| V1 (équipe) | 97,95 % [97,30 ; 98,64] | 1 662 | 256 | 256 / 936 |
| V2 (améliorée) | 98,15 % [97,45 ; 98,82] | 1 417 | 318 | 442 / 936 |
| **V3** | **99,73 % [99,58 ; 99,86]** | **16** | 235 | **927 / 936** |

- **V3 contre V1 et V2** : écart significatif selon le bootstrap par date et McNemar (p < 10⁻³⁰⁰).
- **V2 contre V1** : écart **non établi**, car l'intervalle par date contient 0.
- **Résultats historiques** : V1 95,47 % et V2 98,60 % portaient sur les vignettes du manifeste. Ils ne sont pas comparables à ce tableau.
- **Validation** : V2 99,30 % et V3 99,76 % (P001–P100), sur des vignettes différentes.
