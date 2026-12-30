# Galerie de démonstration UFPR04

La galerie est une sélection a posteriori et ne mesure pas la performance générale. Elle concerne uniquement les neuf polygones P001–P009 de la configuration UFPR04 existante. Les zones hors de ces polygones restent visibles dans le recadrage mais sont assombries après analyse et ne sont pas surveillées. Aucune affirmation n'est faite sur les places situées hors de ce périmètre.

Les images de `demo_images/final_demo/` sont des copies octet pour octet des images locales d'origine. Le manifeste enregistre les chemins de provenance, les empreintes, les jeux de données, les dates, les annotations et les prédictions de chaque place, ainsi que le statut de validation sur le secteur. Il contient aussi les empreintes du modèle et de ses ressources. Si ces ressources, les contours du secteur ou une image changent, l'interface demande de reconstruire la sélection.

La sélection actuelle comporte **10 images** parmi 18 cas admissibles : huit images du jeu `demo` et deux du jeu `valid`, utilisé lors de la calibration du modèle. Elle représente sept dates et des niveaux d'occupation de 0 à 9 places annotées. La comparaison a porté sur 36 images locales annotées : 33 acceptées et 3 refusées ; 15 des images acceptées avaient au moins une erreur dans les neuf places du secteur. Les cas non sélectionnés, leurs annotations, les prédictions et les motifs de refus restent dans `demo_images/final_demo/evaluation_generale.json`. Ce document complète, sans remplacer ni modifier, les évaluations générales du projet.

Dans la page **Analyser**, sélectionner une photo de démonstration, choisir le secteur de neuf places puis cliquer sur **Analyser le parking**. À chaque clic, l'image complète est traitée par le pipeline normal, sans transmettre d'annotation ; ses contrôles de qualité et de caméra restent actifs. Les neuf résultats sont ensuite sélectionnés et le rendu est recadré. Le recadrage fixe `[619, 112, 1008, 720]` utilise les coordonnées de la référence 1280 × 720 ; après analyse, les vues avant et après proviennent de l'image recalée par le pipeline. L'image source complète reste accessible. Les valeurs affichées sont les prédictions réellement obtenues, y compris si elles diffèrent de la sélection initiale.

Pour reconstruire et réévaluer la galerie depuis la racine du projet :

```powershell
python -m scripts.preparer_galerie_finale
```

Le script applique d'abord le modèle à l'image complète, compare ensuite seulement les prédictions aux annotations, conserve les erreurs et refus, puis choisit jusqu'à dix images correctes sur les neuf places. Il privilégie la diversité d'occupation et de dates ; les images de démonstration sont préférées à celles de validation lorsque les autres critères sont égaux. Il n'écrase pas une copie existante de contenu différent.
