# Diagnostic complémentaire V3

Ce diagnostic est une aide à la revue, pas une annotation de vérité terrain. Le modèle et la configuration gelés n'ont pas été modifiés. Les résultats historiques ne mesurent pas une version corrigée.

## Constat sur cinq images de démonstration

Les cinq images 01 à 05 ont été acceptées. Pour chacune, 50 régions sont non analysées ; la liste, leurs motifs, les scores des autres régions et les incertitudes sont dans `artifacts/diagnostic_v3/regions.csv`. Les contours et leurs identifiants sont représentés sur les images du même dossier. Les temps relevés sur cette machine vont de 3,6 à 4,5 s par image ; ils dépendent du matériel et de la charge.

Sur `03_charge`, des véhicules sont visibles à gauche de l'ensemble des polygones. Ils nécessitent une revue : l'image seule ne prouve pas qu'ils sont stationnés dans des places physiques. En haut, la documentation V3 signale des décalages possibles pour P106–P111. P239, P245 et P248 sont des rejets proposés dans le guide de revue, pas des places à réactiver automatiquement. Les régions P250–P256 sont partiellement masquées par la végétation sur cette vue. Les polygones non fiables peuvent aussi chevaucher d'autres régions : examiner leur motif avant toute décision.

Un état « incertaine » dans le CSV peut provenir de la proximité du seuil SVM ou d'un désaccord avec le fond vide ; ce n'est pas une erreur confirmée. Un état libre ou occupé n'est pas une preuve de correction. Il reste à annoter indépendamment chaque véhicule visible et chaque place, puis à distinguer absence de configuration, désactivation, mauvais contour, erreur de prédiction, véhicule hors place et zone indéterminable. L'inventaire ne prétend pas effectuer ces distinctions automatiquement.

## Reproduction

```powershell
$images = Get-ChildItem demo_images/v3 -Filter '*.jpg' | Where-Object { $_.Name -match '^0[1-5]_' }
.\.venv\Scripts\python.exe -m smartparking.diagnostic_v3 --sortie artifacts/diagnostic_v3 $images.FullName
.\.venv\Scripts\python.exe -m smartparking.app_smartparking
```

Pour la revue par rangée, utiliser les propositions et le mode rangée déjà présents ; renseigner le dossier des images originales indiqué dans `annotations/v3/geometrie/GUIDE_REVUE_GEOMETRIE.md` :

```powershell
.\.venv\Scripts\python.exe -m smartparking.revue_geometrie reviser --reviseur A --images-root 'CHEMIN_VERS_PUCPR'
```

## Travaux restant nécessaires

- Double revue géométrique des candidates et vérification des éventuels emplacements absents ; une configuration expérimentale ne doit être publiée qu'après cette revue. Le chargeur V3 vérifie actuellement l'empreinte de la configuration d'origine et réapplique les désactivations gelées.
- Évaluation d'un détecteur auxiliaire sur des boîtes de véhicules annotées indépendamment, y compris les petites voitures lointaines et les véhicules hors place. Les poids préentraînés de Faster R-CNN existent dans [Torchvision](https://docs.pytorch.org/vision/master/models/faster_rcnn.html). [Ultralytics](https://www.ultralytics.com/license) propose des modèles sous AGPL-3.0 ou licence Enterprise ; vérifier la compatibilité juridique et les droits des poids avant intégration. Aucune performance sur ces images n'a été établie ici et aucun détecteur n'est activé.
- Constituer des annotations par date, développement et évaluation séparés. Mesurer couverture des places, IoU géométrique, véhicules non associés, faux positifs et faux négatifs d'occupation, régions indéterminables et temps, sur les mêmes images. Ne pas régler sur les labels Test. Sans ces références, aucun gain ni comparaison avant/après corrigé ne peut être quantifié.
