# Guide des annotateurs — pilote V3

Merci de participer au pilote. Il sert à vérifier que les places sont bien dessinées et que deux personnes, travaillant **séparément**, donnent les mêmes réponses. Comptez une séance par personne ; le temps exact est justement ce que l'on mesure.

## 1. Règles d'indépendance (importantes)

- Chacun travaille **seul**, avec **son propre identifiant** (`A`, `B`, …). Ne regardez pas les fichiers de l'autre annotateur et n'en discutez pas avant que les deux aient terminé.
- Ne consultez **aucune prédiction** (démo V1/V2, modèles) ni aucun fichier XML pour ces images.
- En cas de doute, ne devinez pas : utilisez **« incertain » (-1)**.

## 2. Lancer l'outil

Depuis le dossier du projet :

```powershell
.\.venv\Scripts\python.exe -m smartparking.annotate_places --annotateur A --images-root C:\Users\USER\Datasets\PKLot\extrait\PKLot\PKLot\PUCPR
```

L'image originale 1280×720 s'affiche. Les boutons **Zoom + / Zoom -** et les barres de défilement permettent de bien voir les places lointaines (le zoom ne change pas les coordonnées enregistrées). Tout est **sauvegardé automatiquement** à chaque clic : vous pouvez fermer et reprendre plus tard.

## 3. Étape A — revue de la géométrie (mode « Revue géométrie »)

Seules les places **P101 et suivantes** sont concernées (elles ne sont pas encore validées). Sur la première image, puis en vérifiant sur quelques autres :

1. Cliquez dans une place pour la sélectionner (contour épais, sommets jaunes).
2. Choisissez :
   - **Valide** — le polygone suit la place (lignes peintes, bordures) à quelques pixels près ;
   - **À corriger** — faites glisser les sommets jaunes vers les coins réels de la place ; la décision passe automatiquement à « à corriger » ;
   - **Rejeter** — ce n'est pas une place (îlot, herbe, passage piéton, zone pavée sans marquage), elle est presque entièrement cachée (arbre), ou coupée par le bord de l'image.
3. Couleurs : bleu = pas encore revue, vert = valide, jaune = à corriger, gris = rejetée.

## 4. Étape B — états des places (mode « États 0/1/-1 »)

Pour **chaque image**, renseignez **toutes** les places affichées : les candidates P101+ et **10 places P001–P100** (contrôle de qualité ; annotez-les exactement comme les autres).

- **Clic** dans une place : non annotée → **0** → **1** → **-1** → 0 …
- **Touches** (sur la place sélectionnée) : `0` libre, `1` occupée, `U` incertain, `Suppr` effacer.
- Couleurs : cyan pointillé = non annotée, vert = libre, rouge = occupée, orange = incertain.
- Quand plus rien n'est cyan, cliquez **« Image terminée »** (refusé s'il reste une place non annotée), puis **Suivante**.

### Définitions

| Valeur | Quand l'utiliser |
|---|---|
| **1 — occupée** | un véhicule stationné (voiture, camionnette, moto) couvre une partie de la place telle qu'on ne pourrait pas s'y garer, y compris une voiture à cheval sur deux places |
| **0 — libre** | aucun véhicule stationné : asphalte visible, même avec une **ombre**, une flaque, un reflet, des feuilles au sol, ou un piéton qui passe |
| **-1 — incertain** | on ne peut pas décider : place cachée (arbre, véhicule qui roule dans l'allée), trop sombre (aube, soir), trop floue ou trop petite pour trancher |

Cas fréquents : une ombre noire sur une place vide reste **0** ; une voiture garée très sombre à l'ombre est **1** ; une place à moitié hors de l'image est **-1** (et « Rejeter » en géométrie).

## 5. Temps

Le chronomètre tourne tant qu'une image est affichée. **Fermez l'outil pendant une pause**. Les durées servent à estimer le travail pour l'annotation complète (environ 170 images).

## 6. Fichiers produits (ne pas modifier à la main)

Dans `annotations/v3/pilote/labels/` :

- `etats_<id>.csv` — une ligne par place annotée (image, place, type, valeur, horodatage) ;
- `temps_<id>.csv` — durée par image et images terminées ;
- `geometrie_<id>.csv` — décision par place candidate, sommets d'origine et corrigés, commentaire.

À la fin, signalez simplement que vous avez terminé. Les désaccords seront arbitrés par une troisième personne **après** le calcul de l'accord entre annotateurs.
