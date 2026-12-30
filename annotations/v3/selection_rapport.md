# Rapport de sélection V3 (généré par `smartparking/pklot_raw.py`)

Ne pas modifier à la main : relancer `python -m smartparking.pklot_raw construire`.
Les versions précédentes sont archivées dans `historique/` (jamais écrasées).

## Règles

- Heures cibles Train : 6.5, 8, 9.5, 11, 12.5, 14, 15.5, 17 h (version initiale archivée : 6.5, 8, 10, 12, 14, 16, 18.5 h) ; Validation : 6.5, 8, 10, 12, 14, 16, 17.5, 18.5 h.
- Une image par cible, à 90 min au plus de la cible, espacement >= 60 min dans une même date ; égalité : moins d'états manquants, puis la plus ancienne.
- Une image d'occupation intermédiaire (11–40 %) ajoutée par date si aucune n'est déjà retenue (la plus proche de 25 %).
- Train : images avec au plus 4 places sans état (ces places sont exclues) ; Validation : images complètes seulement.
- Train seulement : ajouts « rare_R5 » tant que P096 / P099 ont moins de 10 exemples occupés (choix d'après les états XML Train ; la Validation n'est jamais rééquilibrée).
- Les 10 images du pilote font partie de la sélection Validation (origine « pilote » si ajoutées hors règle) ; une image non pilote à moins de 60 min d'une image pilote ajoutée est retirée.
- Sélection entièrement déterministe (aucun tirage aléatoire) : relancer la commande redonne la même liste.

Images retirées par la règle d'espacement autour du pilote : `2012-10-17_07_59_36`.

## Train

- Images sélectionnées : **141** sur 2272 disponibles (21 dates sur 21).
- Origines : {'cible_06h30': 15, 'cible_08h00': 19, 'cible_09h30': 16, 'cible_11h00': 16, 'cible_12h30': 16, 'cible_14h00': 17, 'cible_15h30': 17, 'cible_17h00': 17, 'rare_R5': 8}.

« Disponibles » = distribution naturelle de toutes les images admissibles du split ; « Sélection » = images retenues.

| Critère | Disponibles (naturel) | Sélection | Distance de variation totale |
|---|---|---|---|
| Heure | 05-06h 7%, 07-09h 24%, 10-13h 32%, 14-17h 33%, 18-19h 3% | 05-06h 9%, 07-09h 25%, 10-13h 30%, 14-17h 30%, 18-19h 6% | 0.046 |
| Occupation P001–P100 (%) | 0-10 33%, 11-40 7%, 41-70 25%, 71-100 35% | 0-10 29%, 11-40 6%, 41-70 24%, 71-100 41% | 0.066 |
| Météo | Cloudy 35%, Rainy 20%, Sunny 45% | Cloudy 32%, Rainy 18%, Sunny 50% | 0.047 |
| Date | 21 valeurs | 21 valeurs | 0.079 |

| Rangée (taux d'occupation XML) | Disponibles (naturel) | Sélection | Écart (points) |
|---|---|---|---|
| R1 (P001–P022) | 41.2% | 46.6% | +5.4 |
| R2 (P023–P044) | 41.4% | 46.6% | +5.2 |
| R3 (P045–P066) | 56.3% | 62.0% | +5.7 |
| R4 (P067–P088) | 58.4% | 63.8% | +5.4 |
| R5 (P089–P100) | 25.8% | 28.7% | +2.9 |

- Images par date : 1 à 9 ; doublons : 0.
- Écart minimal entre deux images d'une même date : 60 min.
- Étiquettes XML P001–P100 : 6820 libres, 7277 occupées, 3 sans état (exclues).
- Par place : occupées min 9 / médiane 75.5 ; libres min 34 / médiane 65.5.
- Places rares : P096 11 occupées, P099 9 occupées.
- Places avec moins de 10 exemples occupés : 1 ['P099'].

Ajouts « rare_R5 » (traçabilité) :

- `2012-09-12_18_12_43` (Sunny, occupation 71.0 %) : P099 occupée(s)
- `2012-09-14_18_06_32` (Sunny, occupation 57.0 %) : P096 P099 occupée(s)
- `2012-09-17_18_04_20` (Sunny, occupation 79.0 %) : P096 P099 occupée(s)
- `2012-10-16_18_18_56` (Cloudy, occupation 63.0 %) : P096 P099 occupée(s)
- `2012-10-25_18_28_51` (Rainy, occupation 83.0 %) : P096 P099 occupée(s)
- `2012-10-25_19_28_54` (Rainy, occupation 99.0 %) : P096 P099 occupée(s)
- `2012-11-20_18_09_42` (Sunny, occupation 100.0 %) : P096 P099 occupée(s)
- `2012-11-20_19_09_42` (Sunny, occupation 100.0 %) : P096 P099 occupée(s)

## Valid

- Images sélectionnées : **50** sur 970 disponibles (7 dates sur 7).
- Origines : {'cible_06h30': 7, 'cible_08h00': 6, 'cible_10h00': 7, 'cible_12h00': 7, 'cible_14h00': 6, 'cible_16h00': 6, 'cible_17h30': 6, 'cible_18h30': 4, 'pilote': 1}.

« Disponibles » = distribution naturelle de toutes les images admissibles du split ; « Sélection » = images retenues.

| Critère | Disponibles (naturel) | Sélection | Distance de variation totale |
|---|---|---|---|
| Heure | 05-06h 9%, 07-09h 23%, 10-13h 31%, 14-17h 29%, 18-19h 9% | 05-06h 14%, 07-09h 20%, 10-13h 28%, 14-17h 30%, 18-19h 8% | 0.061 |
| Occupation P001–P100 (%) | 0-10 43%, 11-40 8%, 41-70 14%, 71-100 34% | 0-10 46%, 11-40 6%, 41-70 16%, 71-100 32% | 0.046 |
| Météo | Cloudy 32%, Rainy 21%, Sunny 46% | Cloudy 32%, Rainy 22%, Sunny 46% | 0.006 |
| Date | 7 valeurs | 7 valeurs | 0.025 |

| Rangée (taux d'occupation XML) | Disponibles (naturel) | Sélection | Écart (points) |
|---|---|---|---|
| R1 (P001–P022) | 37.0% | 35.0% | -2.0 |
| R2 (P023–P044) | 38.7% | 37.1% | -1.6 |
| R3 (P045–P066) | 47.1% | 46.4% | -0.7 |
| R4 (P067–P088) | 50.4% | 49.5% | -0.9 |
| R5 (P089–P100) | 23.5% | 22.5% | -1.0 |

- Images par date : 4 à 8 ; doublons : 0.
- Écart minimal entre deux images d'une même date : 60 min.
- Étiquettes XML P001–P100 : 3018 libres, 1982 occupées, 0 sans état (exclues).
- Par place : occupées min 2 / médiane 20 ; libres min 19 / médiane 30.
- Places rares : P096 2 occupées, P099 8 occupées.
- Places avec moins de 10 exemples occupés : 6 ['P008', 'P089', 'P091', 'P094', 'P096', 'P099'].

## Limites

- La météo provient du nom de dossier de l'archive officielle (les images du 16/10 sont rangées dans le dossier du 16/09).
- Les places P101+ n'ont pas encore d'étiquette : leur équilibre libre/occupé est inconnu.
- Les ajouts « rare_R5 » sont des images du soir : ils augmentent légèrement la part du soir en Train.
- La Validation contient peu d'images très sombres (voir README) : les conditions les plus sombres seront peu mesurées.
- Les jours consécutifs placés dans des splits différents ne sont pas corrigés (voir README).
