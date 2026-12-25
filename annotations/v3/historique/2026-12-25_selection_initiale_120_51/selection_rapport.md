# Rapport de sélection V3 (généré par `smartparking/pklot_raw.py`)

Ne pas modifier à la main : relancer `python -m smartparking.pklot_raw construire`.

## Règles

- Heures cibles Train : 6.5, 8, 10, 12, 14, 16, 18.5 h ; Validation : 6.5, 8, 10, 12, 14, 16, 17.5, 18.5 h.
- Une image par cible, à 90 min au plus de la cible, espacement >= 60 min dans une même date ; égalité : moins d'états manquants, puis la plus ancienne.
- Une image d'occupation intermédiaire (11–40 %) ajoutée par date si aucune n'est déjà retenue (la plus proche de 25 %).
- Train : images avec au plus 4 places sans état (ces places sont exclues) ; Validation : images complètes seulement.
- Les 10 images du pilote font partie de la sélection Validation (origine « pilote » si ajoutées hors règle).
- Sélection entièrement déterministe (aucun tirage aléatoire) : relancer la commande redonne la même liste.

## Train

- Images sélectionnées : **120** sur 2272 admissibles (21 dates sur 21).
- Origines : {'cible_14h00': 17, 'cible_16h00': 17, 'cible_18h30': 16, 'cible_06h30': 15, 'cible_08h00': 19, 'cible_10h00': 16, 'cible_12h00': 16, 'intermediaire': 4}.

| Critère | Admissibles | Sélection | Distance de variation totale |
|---|---|---|---|
| Heure | 05-06h 7%, 07-09h 24%, 10-13h 32%, 14-17h 33%, 18-19h 3% | 05-06h 11%, 07-09h 25%, 10-13h 30%, 14-17h 22%, 18-19h 12% | 0.13 |
| Occupation (%) | 0-10 33%, 11-40 7%, 41-70 25%, 71-100 35% | 0-10 32%, 11-40 7%, 41-70 28%, 71-100 32% | 0.03 |
| Météo | Cloudy 35%, Rainy 20%, Sunny 45% | Cloudy 34%, Rainy 18%, Sunny 48% | 0.03 |
| Date | 21 valeurs | 21 valeurs | 0.08 |

- Images par date : 1 à 8.
- Écart minimal entre deux images d'une même date : 60 min.
- Étiquettes XML P001–P100 : 6216 libres, 5778 occupées, 6 sans état (exclues).
- Par place : occupées min 7 / médiane 60 ; libres min 32 / médiane 60.
- Places avec moins de 10 exemples occupés : 2 ['P096', 'P099'].

## Valid

- Images sélectionnées : **51** sur 970 admissibles (7 dates sur 7).
- Origines : {'cible_06h30': 7, 'cible_08h00': 7, 'cible_10h00': 7, 'cible_12h00': 7, 'cible_14h00': 6, 'cible_16h00': 6, 'cible_17h30': 6, 'pilote': 1, 'cible_18h30': 4}.

| Critère | Admissibles | Sélection | Distance de variation totale |
|---|---|---|---|
| Heure | 05-06h 9%, 07-09h 23%, 10-13h 31%, 14-17h 29%, 18-19h 9% | 05-06h 14%, 07-09h 22%, 10-13h 27%, 14-17h 29%, 18-19h 8% | 0.05 |
| Occupation (%) | 0-10 43%, 11-40 8%, 41-70 14%, 71-100 34% | 0-10 45%, 11-40 6%, 41-70 16%, 71-100 33% | 0.03 |
| Météo | Cloudy 32%, Rainy 21%, Sunny 46% | Cloudy 31%, Rainy 22%, Sunny 47% | 0.01 |
| Date | 7 valeurs | 7 valeurs | 0.04 |

- Images par date : 5 à 8.
- Écart minimal entre deux images d'une même date : 30 min.
- Étiquettes XML P001–P100 : 3033 libres, 2067 occupées, 0 sans état (exclues).
- Par place : occupées min 2 / médiane 21 ; libres min 19 / médiane 30.
- Places avec moins de 10 exemples occupés : 4 ['P091', 'P094', 'P096', 'P099'].

## Limites

- La météo provient du nom de dossier de l'archive officielle (les images du 16/10 sont rangées dans le dossier du 16/09).
- Les places P101+ n'ont pas encore d'étiquette : leur équilibre libre/occupé est inconnu.
- Les jours consécutifs placés dans des splits différents ne sont pas corrigés (voir README).
