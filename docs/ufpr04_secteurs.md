# UFPR04 : couverture et mode par secteur

La configuration officielle couvre **28 polygones**, pas l'ensemble du parking. Les images locales UFPR04 examinées ont une résolution de 1280 × 720, notamment les vues peu occupées `2012-12-08_07_30_02.jpg`, `2012-12-08_12_00_07.jpg`, `2012-12-22_09_40_05.jpg` et la vue occupée `2012-12-17_09_50_05.jpg`. Les images du dépôt et la référence du modèle sont à cette résolution. Les arbres masquent plusieurs zones ; d'autres sont tronquées aux bords de l'image ou difficiles à distinguer des voies de circulation. Ces éléments ne permettent pas de confirmer automatiquement des contours supplémentaires et leur correspondance physique à partir des données examinées. Aucune nouvelle région n'est donc présentée comme une place vérifiée. Aucune proposition automatique de place supplémentaire n'a été validée ici.

`configs/parking_ufpr04_secteurs_experimental.json` conserve à l'identique les 28 régions et la référence officielles. Il définit en plus le secteur **Rangée P001–P009**, limité à l'union des neuf polygones existants ; le reste de l'image est assombri. Ce n'est pas une affirmation que toute la rangée physique ou tout le parking est couvert. La configuration expérimentale est comparée à l'originale et à son empreinte avant utilisation. Le pipeline vérifie normalement l'intégrité du modèle, la qualité et le cadrage avec les 28 régions ; le choix du secteur est appliqué aux résultats après inférence. Les valeurs et scores des neuf places ne sont pas recalculés. Aucun fichier d'annotation n'est lu à l'inférence.

Dans **Analyser**, choisir la zone surveillée puis analyser une image. Le secteur sélectionné figure dans le rapport enregistré et détermine les résultats affichés dans l'historique et la vue d'ensemble. La section d'évaluation dans **Aide** décrit toujours l'évaluation historique des 28 places, et ne constitue pas une évaluation indépendante de la nouvelle présentation sectorielle.

## Comparaison reproductible

Après activation de l'environnement Python :

```powershell
python -m scripts.evaluer_secteurs_ufpr04
```

Le script produit trois comparaisons dans `docs/figures/ufpr04_secteurs/` : à gauche les 28 régions d'origine, à droite les neuf régions du secteur. Il n'y a **aucun gain de couverture** ; le changement est une délimitation explicite. Le fichier `comparaison.json` contient les résultats réels, sans lecture des étiquettes. Sur les trois images retenues, les neuf prédictions et scores sélectionnés sont identiques à ceux de l'analyse des 28 places. Ces essais couvrent des images prédites peu, légèrement et fortement occupées ; ce n'est pas une mesure de précision sur de nouvelles places.

Pour étendre la couverture, il faudra établir de nouveaux contours depuis des vues non masquées de la même caméra, vérifier séparément leur géométrie et leur classification sur plusieurs images, puis les conserver dans une configuration expérimentale distincte. Les résultats actuels ne permettent pas d'annoncer une couverture complète.
