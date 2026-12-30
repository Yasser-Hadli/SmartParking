# Guide de revue géométrique V3 — places candidates P101 à P256

**But** : décider, place par place, si chaque polygone candidat correspond à **une seule place réelle**, avant
toute annotation des états libre / occupé. Deux réviseurs (provisoirement **A** et **B**) font la revue
**complète et indépendante** des 156 places. Les désaccords sont ensuite arbitrés ensemble.

Rien n'est validé automatiquement : ni les polygones d'origine, ni les propositions d'extrapolation, ni les
polygones du mode rangée. Les alertes affichées par l'outil **informent**, elles ne décident pas.

## 1. Règles d'indépendance

- Chacun travaille **seul**, avec son identifiant (`A` ou `B`). Ne pas regarder l'écran ni les fichiers de l'autre.
- L'outil n'ouvre que le dossier `revues/<identifiant>/` du réviseur ; il refuse un historique écrit par un autre.
- Ne pas discuter des places avant que les **deux** revues soient terminées.
- L'outil n'affiche **aucun** état libre/occupé (ni XML, ni prédiction de modèle). Les contours verts fins sont
  ceux des places officielles P001–P100 : un **repère géométrique** seulement.

## 2. Lancement

```powershell
.\.venv\Scripts\python.exe -m smartparking.revue_geometrie reviser --reviseur A --images-root C:\Users\USER\Datasets\PKLot\extrait\PKLot\PKLot\PUCPR
```

(`--reviseur B` pour le second réviseur.) La fenêtre s'ouvre en plein écran ; elle a été vérifiée sur un écran
1920×1080 avec une mise à l'échelle Windows de 150 %. Le travail est enregistré **à chaque action** :
fermer la fenêtre et relancer la même commande reprend exactement là où l'on s'était arrêté.

## 3. L'écran

| Zone | Contenu |
|---|---|
| Gauche | liste des 156 places et leur statut ; filtre par groupe (rangées H1–H4 du haut, prolongements, rangée pavée) |
| Centre | vue agrandie de la place sur l'image principale ; sommets jaunes déplaçables à la souris |
| Bas | **galerie des 8 images de revue** : la même zone à 8 moments (aube presque vide, occupation intermédiaire, parking chargé à midi et le soir, 3 météos). Cliquer une vignette la met en image principale |
| Droite | vue d'ensemble, informations, **alertes**, boutons de décision, commentaire, mode rangée |

Couleurs dans la vue centrale : **jaune** = géométrie de travail ; **bleu pointillé** = candidat d'origine ;
**orange pointillé** = proposition d'extrapolation ; **vert fin** = contours officiels P001–P100 ; **gris** = autres places.

## 4. Décider pour une place

Regarder la place sur **plusieurs vignettes**, surtout celles où le parking est chargé : une place correcte
contient **une seule voiture**, entière, quand elle est occupée, et tombe entre les lignes blanches quand elle est vide.

| Décision | Quand | Effet |
|---|---|---|
| **Conserver l'original** | le polygone d'origine (bleu) est correct | géométrie = original |
| **Adopter la proposition** | la proposition affichée (extrapolation ou mode rangée) est correcte | géométrie = proposition |
| **Valider ma correction** | après avoir déplacé les sommets à la main | géométrie = sommets corrigés |
| **Rejeter** | pas une place (herbe, allée, îlot), place invisible, ou doublon. **Commentaire obligatoire** | place exclue |

- « Afficher l'original » / « Afficher la proposition » changent la géométrie de travail **sans décider**.
- Déplacer un sommet remet la place « à revoir » jusqu'à « Valider ma correction ».
- **Annuler (Ctrl+Z)** revient à l'état précédent de la place sélectionnée ; l'annulation est elle-même historisée.
- Une alerte **BLOQUANTE** (sommet hors image, polygone croisé, surface nulle) empêche de valider ; seule la
  décision « Rejeter » reste possible. Les autres alertes (chevauchement, orientation, surface atypique)
  n'empêchent rien : les lire, puis décider.
- Ordre des sommets conseillé : haut-gauche, haut-droite, bas-droite, bas-gauche (l'outil le recalcule).

## 5. Cas particuliers

- **P225–P248 (prolongements des rangées officielles)** : une proposition extrapolée à partir des contours
  officiels voisins est disponible (« Afficher la proposition »). Elle n'est **pas validée** : la comparer à
  l'original sur les vignettes chargées.
- **P239, P245, P248** : « rejet proposé » d'après l'avis visuel de l'étape 2 (bout d'îlot sur l'herbe). À
  **confirmer ou infirmer** : rien n'est rejeté tant qu'un réviseur ne clique pas « Rejeter ».
- **Rangées du haut P101–P224 : mode rangée.**
  1. Sélectionner une place de la rangée, cliquer « Activer » : la vue montre la demi-rangée autour d'elle.
  2. Cliquer les **4 coins** de la portion de rangée : haut-gauche, haut-droite, bas-droite, bas-gauche.
  3. Choisir la **1re place** (identifiant de la place la plus à gauche de la portion) et saisir le
     **nombre de places réellement visibles** entre ces coins.
  4. « Générer les polygones » : l'outil découpe le quadrilatère en tenant compte de la perspective.
  5. Revoir **chaque** place générée : « Adopter la proposition », corriger ses sommets, ou rejeter.
  - Si le nombre réel de places dépasse les identifiants disponibles dans le groupe, l'outil refuse : le
    noter en **commentaire** sur la dernière place (ce cas sera traité à l'arbitrage).
  - Si le groupe compte plus d'identifiants que de places réelles, rejeter les identifiants en trop
    (commentaire : « doublon » ou « pas de place »).
- **Place coupée par le bord de l'image** : la retenir seulement si plus de la moitié de la place est visible.
- **Place cachée par un arbre** sur la plupart des vignettes : rejeter (commentaire « occultée »).

## 6. Fichiers produits (par réviseur)

| Fichier | Contenu |
|---|---|
| `revues/<id>/historique.csv` | **toutes** les actions, en ajout seul (jamais réécrit) : horodatage, place, action, sommets avant/après, décision, commentaire, alertes |
| `revues/<id>/decisions.csv` | état courant par place, recalculé depuis l'historique |

## 7. Après les deux revues : comparaison, arbitrage, validation

1. `python -m smartparking.revue_geometrie comparer` écrit `desaccords.csv` (toutes les places) et, s'il
   n'existe pas encore, `arbitrage.csv` : une ligne par désaccord, colonnes de décision **vides**. Un
   `arbitrage.csv` existant n'est jamais réécrit.
   - Accord : les deux réviseurs retiennent la place et leurs polygones se recouvrent à **IoU ≥ 0,80**
     (polygone final = moyenne des sommets), ou les deux la rejettent.
2. Les arbitres (A, B et une troisième personne) remplissent `arbitrage.csv` ensemble :
   `decision` = `retenir` ou `exclure` ; pour `retenir`, `source_points` = `A`, `B` ou `manuel` (alors
   `points` = « x y;x y;x y;x y » en pixels 1280×720) ; `arbitres` = noms (obligatoire) ; `commentaire`.
   Une ligne laissée vide = désaccord **non arbitré** : la place est **exclue**.
3. `python -m smartparking.revue_geometrie valider` produit `places_validees_1280.json` : refusé si une
   revue est incomplète ou si une géométrie retenue est invalide ; les places exclues y sont listées avec
   leur motif, et les empreintes des fichiers de revue et d'arbitrage y sont enregistrées. Ce fichier n'est
   jamais écrasé automatiquement. C'est le **seul** fichier de géométrie P101+ lu par l'outil d'annotation.

## 8. Durée estimée (à mesurer)

Environ 2 h à 4 h 30 par réviseur pour les 156 places, **en deux séances de 2 h au plus**. Ce sont des
estimations : chronométrer les 10 premières places et noter le temps réel.
