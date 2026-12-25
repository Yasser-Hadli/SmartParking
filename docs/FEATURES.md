# Extraction de descripteurs (HOG & LBP) — SmartParking

## Périmètre
Ce module implémente l'extraction déterministe de descripteurs visuels pour les vignettes de places de parking (`96x96`, `uint8`, `BGR`) issues de `data/experiment_v1/manifest.csv` (avec `data/experiment_v1/metadata_subset.csv` pour la traçabilité) :

- `smartparking/features.py` : extraction unitaire et par lot (`hog`, `lbp`, `hog_lbp`).
- `smartparking/feature_dataset.py` : lecture du manifeste en chemins relatifs, décodage portable et assemblage `(X, y, indices)` par split (`train`, `valid`, `test`).
- `tests/test_features.py` : tests unitaires et de cohérence sur les splits.

## Paramètres et dimensions
- **HOG** : `orientations=9`, `pixels_per_cell=(8, 8)`, `cells_per_block=(2, 2)`, `block_norm="L2-Hys"`, `transform_sqrt=True` -> **4356** dimensions (`float32`).
- **LBP** : `P=8`, `R=1.0`, `method="uniform"`, histogramme normalisé sur 10 bins -> **10** dimensions (`float32`).
- **Concaténation (`hog_lbp`)** : `np.concatenate([hog, lbp])` -> **4366** dimensions (`float32`).

## Contrat d'entrée / sortie
- Entrée : tableau NumPy `uint8` de forme `(96, 96, 3)` en BGR (conversion interne en niveaux de gris `uint8`).
- Sortie `extract_features` : matrice 2D `(N, D)` en `float32`, valeurs finies, ordre d'origine conservé.
- Sortie `build_split_features` : `(X, y, indices)` avec `y` en `int64` (`0` = libre, `1` = occupée) et `indices` alignés sur le manifeste.

## Limites et séparation des rôles
- Aucun entraînement, normalisation, sauvegarde de cache disque ni modification des modules de l'équipe n'est inclus ici (l'entraînement et le choix des hyperparamètres reviennent à Malak).
- Les splits (`train`, `valid`, `test`) restent strictement séparés pour éviter toute fuite de données.

## Étude comparative
La justification mesurée des choix (taille 96 × 96, boîtes englobantes, absence de filtre, niveaux de gris, HOG + LBP et leurs paramètres) est dans [ETUDE_COMPARATIVE.md](ETUDE_COMPARATIVE.md).
