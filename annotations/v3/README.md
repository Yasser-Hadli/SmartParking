# SmartParking V3 — préparation des données (pilote d'annotation)

V3 est une **nouvelle version, développée à part**. Elle ne modifie, ne remplace et ne déplace aucun fichier de :

- **V1** (version de l'équipe) : `data/experiment_v1/manifest.csv`, `data/processed/`, `configs/parking_auto.json`, `smartparking/features.py`, `classifier.py`, `demo_predict.py`, `models/svm_pipeline.joblib`, … ;
- **V2** (version améliorée) : `smartparking/pipeline_v2.py`, `app_demo.py`, `config_v2.py`, `config_complet.py`, `configs/parking_v2_ajuste.json`, `configs/parking_complet.json`, `models/v2/`, `docs/AMELIORATIONS_V2.md`, ….

V3 lit certains de ces fichiers (manifeste pour la liste des dates Train/Validation, `parking_auto.json` pour la correspondance, `parking_complet.json` pour la géométrie candidate) **sans jamais les écrire**.

**État : sélections corrigées (étape 2bis) et outil de revue géométrique prêt ; revue humaine et pilote non commencés.** Aucun modèle V3 n'est entraîné ; aucune géométrie P101+ n'est validée ; aucune étiquette P101+ n'existe encore.

## Contenu du dossier

| Fichier | Rôle | Produit par |
|---|---|---|
| `correspondance_p001_p100_xml.csv` | P001–P100 ↔ identifiants XML PKLot, IoU, décalage, polygone XML en 1280×720 | `pklot_raw.py` |
| `images_train_valid.csv` | les 3 537 images Train/Validation : date, heure, météo, états XML (libres, occupées, sans état) | `pklot_raw.py` |
| `selection_train.csv`, `selection_valid.csv` | images retenues pour le jeu V3 (règles ci-dessous) | `pklot_raw.py` |
| `selection_rapport.md` | règles, représentativité, effectifs par place | `pklot_raw.py` |
| `pilote/selection_pilote.csv` | les 10 images du pilote, avec leur strate | `pklot_raw.py` |
| `pilote/geometrie_candidates_1280.json` | polygones candidats P101–P256 en 1280×720, **statut « candidat » (non validés)** | `pklot_raw.py` |
| `pilote/controle_aveugle_tirage.csv` | 10 places P001–P100 tirées par image pilote (sans état) | `pklot_raw.py` |
| `historique/<étiquette>/` | anciennes sélections et leur rapport, avec `SHA256SUMS` — **jamais écrasées** (`2026-12-25_selection_initiale_120_51` : 120 Train / 51 Validation) | `pklot_raw.py archiver` |
| `geometrie/images_revue.csv` | les 8 images Train/Validation de la revue géométrique (strate, météo ; aucun état) | `pklot_raw.py` |
| `geometrie/propositions_extrapolees_1280.json` | propositions P225–P248 extrapolées des contours XML voisins, **non validées** (P239, P245, P248 : « rejet proposé ») | `revue_geometrie.py propositions` |
| `geometrie/figures/` | figures avant (candidats) / après (propositions) sur 6 images de revue | `revue_geometrie.py figures` |
| `geometrie/GUIDE_REVUE_GEOMETRIE.md` | consignes de la revue géométrique (réviseurs A et B) | rédigé |
| `geometrie/revues/<id>/` | **créé par l'outil** pendant la revue : `historique.csv` (ajout seul), `decisions.csv` | réviseurs |
| `GUIDE_ANNOTATEURS.md` | consignes pour les deux annotateurs | rédigé |
| `pilote/labels/` | **créé par l'outil** quand les annotateurs travaillent (`etats_<id>.csv`, `temps_<id>.csv`, `geometrie_<id>.csv`) | annotateurs |

Les fichiers générés ne doivent pas être modifiés à la main. Pour les reconstruire (résultat identique, vérifié) :

```powershell
.\.venv\Scripts\python.exe -m smartparking.pklot_raw construire --pklot-root C:\Users\USER\Datasets\PKLot
.\.venv\Scripts\python.exe -m smartparking.revue_geometrie propositions
```

Protections : `construire` refuse de modifier une sélection qui n'a pas été archivée (`pklot_raw archiver --etiquette <nom>`, qui refuse lui-même d'écraser une archive) ; il ne réécrit jamais `pilote/geometrie_candidates_1280.json` si son contenu diffère ; tout autre fichier dérivé des XML doit être identique d'une construction à l'autre. `revue_geometrie propositions` refuse d'écraser des propositions différentes.

`--pklot-root` doit contenir `xml_train_valid/` (les XML **des 31 dates Train/Validation uniquement**). Les images originales sont attendues sous `extrait/PKLot/PKLot/PUCPR/` (pour l'outil d'annotation). Ces données restent **hors du dépôt**.

## Données sources et règles

- **Archive officielle PKLot** (UFPR, licence CC BY 4.0, citer Almeida et al., 2015), SHA-256 `e89bbc1dc735298c478688d50c7a682fb3b0076a87b6634923132709f2d2fa9b`.
- **États P001–P100** : XML officiels, via `correspondance_p001_p100_xml.csv` (affectation une à une, IoU min 0,910, second candidat < 0,3). Les numéros XML **ne sont pas** les numéros P### (10 sur 100 coïncident).
- **État XML absent = inconnu**, jamais « libre ». Ces places sont exclues de l'entraînement et de l'évaluation. (L'export Roboflow utilisé par V1 les avait converties en « libre » : 237 vignettes du manifeste V1 sont concernées ; V1 n'est pas corrigé, ce fait est seulement documenté.)
- **Coordonnées** : 1280×720 → 640×640 par `x × 0,5` et `y × 0,8889` (mesuré sur 6 images : 0,4988–0,5003 et 0,8860–0,8906).
- **Particularités de l'archive** : les fichiers du 16/10/2012 sont rangés dans le dossier du 16/09 (la date est toujours lue dans le **nom** du fichier) ; l'image `2012-11-06_18_48_46.jpg` n'a pas de XML.

## Découpage Train / Validation / Test

- Le découpage **par date** de V1 est conservé : Train 24 dates, Validation 7, Test 6 (règle officielle PKLot : une journée dans un seul ensemble).
- **24 dates Train, mais 21 utilisables** : les 30/10, 06/11 et 07/11 n'ont aucune image dont les XML sont complets (97 à 99 places sans état). Elles restent Train dans V1, mais V3 ne les utilise pas.
- **Test** : aucune image ni aucun XML Test n'est lu par la préparation V3. `pklot_raw.py` n'accepte que les dates Train/Validation du manifeste (liste blanche) et échoue si un XML d'une autre date est présent. *Transparence : à l'étape de téléchargement, les 4 474 images PUCPR (dont 936 des dates Test) ont été décodées une fois pour vérifier leur lisibilité et leur taille ; aucune n'a été regardée ni analysée, aucun XML Test n'a été extrait.*
- **Ordre prévu pour le Test** (étapes futures, sur autorisation) : liste Test pré-enregistrée à partir des seuls noms de fichiers (heures cibles) avec son SHA-256 → entraînement et choix sur Train/Validation → **gel de V3** (SHA-256) → extraction des XML Test et annotation des P101+ Test → évaluation unique de V1, V2 et V3 sur les mêmes images et les mêmes étiquettes XML pour P001–P100.
- **Risque connu** : 17 paires de jours consécutifs sont dans des splits différents (ex. Train 17/09 → Test 18/09). Des voitures restées sur place la nuit peuvent apparaître des deux côtés. Non corrigé (cela changerait le Test) ; mesuré plus tard par une validation croisée groupée par semaine.

## Sélections

Voir `selection_rapport.md` (généré ; la version précédente est dans `historique/`). En bref : **Train 141 images** sur 21 dates, **Validation 50 images** sur 7 dates.

- Étape 1 : une image d'occupation intermédiaire (11–40 %) par date si absente ; images avec ≤ 4 places sans état admises en Train.
- Étape 2bis (validée) : heures cibles Train 6 h 30, 8 h, 9 h 30, 11 h, 12 h 30, 14 h, 15 h 30, 17 h (distance horaire 0,13 → 0,046) ; 8 ajouts « rare_R5 » en Train (images où P096 / P099 sont occupées ; P096 8 → 11, P099 7 → 9 exemples occupés) ; retrait en Validation de `2012-10-17_07_59_36`, à 30 min de l'image pilote `07_29_34` (écart minimal 30 → 60 min). La Validation n'est jamais rééquilibrée.
- Conséquences : Train est un peu plus occupé que la distribution naturelle (rangées R1–R4 : +5 à +6 points) ; en Validation, 6 places ont moins de 10 exemples occupés (P008, P089, P091, P094, P096, P099) — résultats par place donnés avec intervalle de confiance, R5 évaluée par rangée.
- Éclairage : la Validation contient très peu d'images très sombres (luminance minimale 74 contre 55 en Train) ; résultats à donner par tranche de luminosité.

## Pilote (10 images Validation)

Strates : 5 tranches horaires × occupation faible / forte. La strate **« aube / forte occupation » est vide dans les données** (au plus 11 places occupées sur 100 à 6 h ou avant en Validation, 8 en Train). L'image de repli `2012-10-17_06_29_32` est remplacée par `2012-10-17_07_29_34` (24 % d'occupation) selon une règle écrite avant toute annotation : occupation intermédiaire, même date, la plus proche de 25 %. `pklot_raw.check_pilot` revérifie cette règle à chaque construction.

Limites : 1 seule image intermédiaire ; 5 images sur 10 quasi vides (0 à 4 places occupées). (L'exception d'espacement de 30 min autour de `07_29_34` a été supprimée à l'étape 2bis.) Le pilote vérifie l'annotation, pas l'équilibre des classes, et **ne sert à aucune conclusion sur la résolution**.

### Ce que mesure le pilote

1. **Géométrie** : faite **avant** le pilote, par la revue géométrique séparée (`geometrie/GUIDE_REVUE_GEOMETRIE.md`, double revue A/B complète, arbitrage). `annotate_places.py` ne charge que `geometrie/places_validees_1280.json` (places retenues après arbitrage) et refuse de démarrer sans ce fichier : les places rejetées ou non arbitrées ne peuvent pas être annotées.
2. **États P101+** sur les 10 images, par **deux annotateurs indépendants** : `0` libre, `1` occupée, `-1` incertain ou non visible. Aucun préremplissage, aucune prédiction affichée.
3. **Contrôle aveugle** : 10 places P001–P100 par image (tirage fixe, `controle_aveugle_tirage.csv`), annotées sans voir le XML, puis comparées aux états XML (100 éléments par annotateur, intervalle de Wilson à 95 %).
4. **Durée** par image (chronomètre de l'outil).

### Calculs et règles

- **Kappa de Cohen** sur les couples (image, place P101+) où **les deux** annotateurs ont mis 0 ou 1 : κ = (p_o − p_e) / (1 − p_e), p_e calculé à partir des proportions de 0 et de 1 de chaque annotateur. Publiés à côté : nombre total d'éléments (≤ 10 × N), nombre comparé, nombre avec un seul −1, avec deux −1, accord brut et **PABAK** (kappa ajusté à la prévalence, utile si les places occupées sont rares).
- **−1** : jamais converti ; exclu de l'apprentissage et de l'évaluation. Désaccords (0/1, ou −1 contre 0/1) arbitrés par une troisième personne **après** le calcul du kappa ; sans accord, l'étiquette finale reste −1.
- **Objectifs initiaux** (à confirmer après le pilote) et justification :
  - contrôle aveugle ≥ 98 % — aucune erreur XML trouvée sur 122 places inspectées et le modèle V2 atteint 99,3 % sur Validation : un annotateur sous 98 % ajouterait plus de bruit que l'erreur du modèle ;
  - κ ≥ 0,90 — au-dessus du seuil « presque parfait » de Landis et Koch (0,80), plus strict car la tâche est binaire et visuelle ;
  - ≤ 10 % de −1 par place — au-delà, la place fournit trop peu d'étiquettes fiables : géométrie ou visibilité à revoir.
  Avec 100 éléments, 98 % observés correspondent à un intervalle de Wilson d'environ [93 %, 99,4 %] : c'est un dépistage, pas une mesure précise.

## Revue géométrique (P101–P256)

- Outil : `smartparking/revue_geometrie.py` (navigation sur les 156 places, vue agrandie, galerie de 8 images, correction des sommets, mode rangée, alertes, historique en ajout seul, reprise). Guide : `geometrie/GUIDE_REVUE_GEOMETRIE.md`.
- Images de revue : 8 images complètes Train/Validation **hors sélection Validation et pilote**, par strate (presque vide ×2, intermédiaire ×2, chargé midi ×2, chargé soir ×2), 3 météos. L'occupation XML de P001–P100 sert seulement à classer les images ; aucun état n'est montré.
- Propositions P225–P248 : chaque sommet est ajusté linéairement sur les 6 places XML voisines de l'extrémité de la rangée ; continuité jugée justifiée si résidu ≤ 6 px et coefficient de variation de l'espacement ≤ 0,25 (résidus observés 1,5 à 5,4 px ; CV ≤ 0,234). Statut « proposition_non_validee » ou « rejet_propose » ; le fichier des candidats d'origine n'est jamais réécrit.
- Décision finale : accord A/B (les deux retiennent avec IoU ≥ 0,80, ou les deux rejettent) ; sinon arbitrage (`arbitrage.csv`, rempli par des personnes) ; une place non arbitrée est exclue. `revue_geometrie valider` écrit alors `geometrie/places_validees_1280.json` (jamais écrasé).

## Ce qui n'est pas encore fait

Revue géométrique humaine (A et B) et arbitrage, fichier des places validées, annotation (pilote et complète), étude de résolution 640 / 1280, validation croisée et entraînement V3, liste Test pré-enregistrée, évaluation finale, intégration à la démonstration. Chaque étape attend une autorisation explicite.
