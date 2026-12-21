# Localisation manuelle pour caméra fixe

Le module de localisation n'ouvre aucun fichier d'annotations COCO et ne produit aucune classe prédite. Les régions sont définies une fois sur une image de référence, puis réutilisées sur des images **déjà identifiées comme provenant de la même caméra et du même cadrage**. Leur ID est un identifiant de configuration, pas un identifiant physique fourni par PKLot.

## Référence et vérification visuelle

Référence proposée dans le dataset original :

`train/2012-10-12_06_57_32_jpg.rf.7a4964cda288c397ef66accc865df322.jpg` (640 × 640).

La [comparaison](../artifacts/localization/comparaison_sources.jpg) présente cette image ainsi que celles du 28 octobre 2012 à 14:22:08 et du 9 novembre 2012 à 06:16:30, toutes dans le dossier original `train`. Les lignes de marquage, terre-pleins, arbres et voies semblent alignés ; la géométrie paraît stable sur ces trois images. Il s'agit d'une inspection visuelle limitée : aucune mesure précise ou vérification de toutes les images n'a été réalisée. Une image de 640 × 640 ne garantit pas à elle seule que la caméra ou le cadrage soit correct.

La configuration [parking_vue_fixe_exemple.json](../configs/parking_vue_fixe_exemple.json) contient **cinq régions pilotes** dessinées manuellement dans une rangée, à partir de l'image de référence seulement. Elles servent à vérifier le flux ; elles ne couvrent pas tout le parking et doivent être validées et complétées par Yasser. Des voitures, ombres ou masquages peuvent rendre le contrôle humain difficile. Le label de la caméra dans le JSON est descriptif, pas une identification officielle du dataset.

## Tracer d'autres places

Dans PowerShell, depuis la racine du projet, avec un bureau graphique Windows et OpenCV installé dans `.venv` :

```powershell
Set-Location 'C:\Users\user\SmartParking'
$ReferenceParking = 'C:\Users\user\Desktop\Semestre 9 Anfa\Vision Artificielle\train\2012-10-12_06_57_32_jpg.rf.7a4964cda288c397ef66accc865df322.jpg'
.\.venv\Scripts\python.exe -m smartparking.region_editor --image $ReferenceParking --camera-id 'parking_vue_fixe_exemple' --output 'configs\places_personnalisees.json'
```

Dans la fenêtre : cliquer-glisser avec le bouton gauche pour chaque rectangle ; `u` annule le dernier ; `s` sauvegarde ; `q` ou fermer la fenêtre quitte sans sauvegarder. Les ID `P001`, `P002`, etc. sont attribués dans l'ordre. Vérifier qu'une région correspond à une seule place et conserver le même fichier pour toutes les images de cette caméra. La sauvegarde exige au moins une région et refuse d'écraser un fichier existant : choisir un nouveau nom. L'éditeur crée une nouvelle configuration ; il ne recharge pas ni ne modifie les régions existantes. Les interactions et la sauvegarde ont été simulées automatiquement, mais la fenêtre graphique réelle n'a pas été testée interactivement dans cette session.

Le schéma accepte aussi les polygones définis directement dans le JSON d'exemple. Les coordonnées sont en pixels de l'image de référence, origine en haut à gauche. Pour un rectangle, `x`, `y`, `width`, `height` définissent une zone dont le bord final est exclusif. Pour un polygone, `points` contient au moins trois sommets entiers distincts à l'intérieur de l'image ; les auto-intersections sont rejetées. Les identifiants doivent être uniques et contenir uniquement lettres ASCII, chiffres, `_` ou `-`.

## Démonstration de découpage

```powershell
Set-Location 'C:\Users\user\SmartParking'
$ImageParking = 'C:\Users\user\Desktop\Semestre 9 Anfa\Vision Artificielle\train\2012-11-09_06_16_30_jpg.rf.20c596e8c2a48cf1c83a233315d5311b.jpg'
.\.venv\Scripts\python.exe -m smartparking.localization --image $ImageParking --config 'configs\parking_vue_fixe_exemple.json' --output 'artifacts\localization\nouvelle_demo'
```

Le dossier de sortie doit être vide ou inexistant ; choisir un nouveau nom à chaque exécution. Il contient une vignette PNG 96 × 96 par place, `contours.jpg` avec les identifiants, et `regions.json` avec les boîtes utilisées. Aucun label n'est affiché. Les exemples déjà produits sont dans [demo_reference](../artifacts/localization/demo_reference) et [demo_autre_image](../artifacts/localization/demo_autre_image).

Le module vérifie les dimensions exactes et rejette les images incompatibles ; il n'identifie pas automatiquement la caméra et ne détecte pas le déplacement d'une caméra ou un recadrage de même taille. Vérifier visuellement l'alignement avant l'utilisation et définir une nouvelle configuration si nécessaire. Pour un polygone, la vignette est le rectangle englobant, sans masque ni redressement géométrique : elle peut contenir du contexte ou une partie d'une place voisine. Comparer cette distribution aux crops d'entraînement avant d'interpréter les résultats d'un futur modèle.

## Interface avec la reconnaissance future

```python
import cv2
from smartparking.localization import load_config, extract_spots, attach_predictions

config = load_config('configs/parking_vue_fixe_exemple.json')
image = cv2.imread('une_image_de_la_meme_camera.jpg', cv2.IMREAD_COLOR)
spots = extract_spots(image, config)  # chaque objet : id, image BGR uint8 96x96, bbox

# Plus tard, Aya et Malak produiront des classes pour chaque spot.id.
# resultats = attach_predictions(spots, classes_par_id)
# classes_par_id doit associer chaque ID exactement une fois à 0 ou 1.
```

`0` signifie libre, `1` occupée. `attach_predictions` vérifie les ID et les classes et renvoie les vignettes associées aux seuls résultats fournis par l'appelant ; il n'exécute aucun modèle et ne crée aucun score. Les mêmes prétraitements HOG/LBP et normalisation appris sur Train devront être appliqués par les modules concernés. Pour une évaluation finale, maintenir le protocole Test gelé et éviter d'ajuster les régions ou le modèle à partir de ses labels.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Les tests couvrent les rectangles et polygones, les bords, les dimensions, la reconstruction des crops, la validation des configurations et l'association de classes fournies par l'appelant. La suite existante relit aussi les vignettes du jeu expérimental ; elle peut durer plusieurs minutes.


## Audit de la configuration et des cadrages ? trois images

`configs/parking_final.json` ?tait absent lors de cet audit. La configuration employ?e est donc `configs/parking_vue_fixe_exemple.json` : P01, P02, P03, P04 et P05 sont des **r?gions pilotes non valid?es manuellement**. Elles ont ?t? conserv?es sans modification. Le JSON final devra ?tre cr?? par Yasser apr?s contr?le des places et de leur couverture. Aucune r?gion n'a ?t? inf?r?e automatiquement ni accept?e comme v?rit? terrain.

Les trois images test?es sont dans le dossier `train` de l'export Roboflow (ce nom d?signe ici le split d'origine) : Elles appartiennent respectivement aux journ?es Train, Validation et Test du d?coupage exp?rimental. L'audit a expos? les images et les g?om?tries COCO de ces journ?es, sans lire leurs classes ; il ne faut pas r?gler les r?gions ou choisir le mod?le sur ces r?sultats Test. Pour une ?valuation finale strictement ind?pendante de ces d?cisions d'int?gration, pr?voir des donn?es Test suppl?mentaires rest?es non consult?es.

- `2012-10-12_06_57_32_jpg.rf.7a4964cda288c397ef66accc865df322.jpg` : r?f?rence ;
- `2012-10-28_14_22_08_jpg.rf.9b24ea700759830bc7c9f913e4d92f39.jpg` ;
- `2012-11-09_06_16_30_jpg.rf.20c596e8c2a48cf1c83a233315d5311b.jpg`.

[Contours, comparaisons et rapport](../artifacts/localization/audit_v1) ont ?t? g?n?r?s automatiquement, sans pr?tendre ? une validation visuelle humaine. Le contr?le ORB utilise une estimation affine partielle RANSAC sur les points appari?s de l'image enti?re. Par rapport ? la r?f?rence, le d?placement m?dian brut des points retenus est de 2,04 px pour le 28 octobre (596 points retenus) et de 0,72 px pour le 9 novembre (65 points retenus) ; les r?sidus m?dians apr?s ajustement sont respectivement de 0,61 et 0,71 px. L'estimation donne, aux centres des cinq r?gions, des d?placements de 1,66 ? 1,72 px et de 0,44 ? 0,57 px. Ces valeurs d?pendent des points d?tect?s et du mod?le choisi : elles ne certifient ni l'alignement de chaque marquage, ni la stabilit? d'autres images. Quelques pixels restent significatifs pour ces places ?troites.

### Comparaison COCO, exclusivement hors inf?rence

Le module distinct `smartparking.localization_audit` ouvre les JSON COCO uniquement pour cet audit. Il ne lit ni ne transmet leurs classes. Pour chaque rectangle englobant fixe, il s?lectionne le candidat COCO dont la bo?te a la plus grande IoU, puis sauvegarde les deux vignettes 96 ? 96 c?te ? c?te. Il s'agit de candidats g?om?triques, **pas d'une correspondance physique certifi?e** ; le rapport signale ?galement un ?ventuel candidat r?utilis? pour plusieurs r?gions. Ici les 15 comparaisons ont un recouvrement et aucun candidat n'est r?utilis? dans une m?me image.

Sur la r?f?rence, les r?sultats sont les suivants ; les coordonn?es et IoU des candidats sont identiques sur les deux autres images de cet ?chantillon. Ce fait ne constitue pas une mesure ind?pendante de la stabilit? r?elle : les bo?tes COCO elles-m?mes peuvent ?tre fixes.

| R?gion pilote | Candidat COCO (ID sur la r?f?rence) | IoU | Hauteur fixe / COCO | Centre fixe moins COCO (x, y), px |
|---|---:|---:|---:|---:|
| P01 | 313096 | 0,718 | 38 / 50 | +1 ; +6 |
| P02 | 313097 | 0,613 | 38 / 54 | 0 ; +4 |
| P03 | 313098 | 0,686 | 38 / 50,5 | +1,25 ; +3,75 |
| P04 | 313099 | 0,640 | 38 / 51,5 | +1,25 ; +2,25 |
| P05 | 313100 | 0,603 | 38 / 51,5 | +2,5 ; +3,25 |

Les rectangles fixes sont environ 24 ? 30 % plus courts en hauteur que leurs candidats COCO. Leur position et le contexte inclus diff?rent ; apr?s redimensionnement, la g?om?trie apparente, les contours HOG et les motifs LBP peuvent changer. Il s'agit d'un risque de d?calage de distribution, **pas d'une baisse de performance mesur?e**. L'audit compare les bo?tes candidates aux r?gions actuelles, sans ajuster ces derni?res sur les labels d'une image test. Il faut faire valider les r?gions sur la r?f?rence, puis mesurer l'effet du cadrage avec un protocole et des donn?es appropri?s avant la d?monstration.

Reproduire l'audit dans un nouveau dossier vide :

```powershell
Set-Location 'C:\Users\user\SmartParking'
$DatasetParking = 'C:\Users\user\Desktop\Semestre 9 Anfa\Vision Artificielle'
$ConfigParking = if (Test-Path 'configs\parking_final.json') { 'configs\parking_final.json' } else { 'configs\parking_vue_fixe_exemple.json' }
.\.venv\Scripts\python.exe -m smartparking.localization_audit --dataset $DatasetParking --config $ConfigParking --images 'train/2012-10-12_06_57_32_jpg.rf.7a4964cda288c397ef66accc865df322.jpg' 'train/2012-10-28_14_22_08_jpg.rf.9b24ea700759830bc7c9f913e4d92f39.jpg' 'train/2012-11-09_06_16_30_jpg.rf.20c596e8c2a48cf1c83a233315d5311b.jpg' --output 'artifacts\localization\audit_reproduction'
```

Si la configuration finale est ensuite cr??e pour une autre r?f?rence, fournir les images correspondantes, dont sa r?f?rence ; le script rejette un ensemble ne contenant pas celle-ci. L'audit n'est jamais appel? par `localization.py`.

## Contr?le de cam?ra et contrat d'int?gration

Une mauvaise taille est rejet?e avant toute ?criture : la CLI retourne le code 2 et un message explicite. Pour r?duire les erreurs de routage, `extract_spots(image, config, camera_id=...)` et la CLI `--camera-id` acceptent un identifiant d?clar? par la source et refusent une valeur diff?rente du `camera_id` configur?. Le param?tre est facultatif pour conserver la compatibilit? du code existant. **Cette d?claration ne reconna?t pas la cam?ra** : une mauvaise image 640 ? 640 portant la bonne ?tiquette reste accept?e, tout comme un recadrage de m?me taille. En production, ?tablir l'identit? depuis la source de capture fiable et contr?ler l'alignement ; ne pas d?duire la cam?ra de la seule r?solution.

L'entr?e de `extract_spots` est une image NumPy OpenCV BGR `uint8`, taille exacte du JSON. La sortie est une liste ordonn?e de `SpotCrop` : `id`, `image` BGR `uint8` de forme `(96, 96, 3)` et `bbox` `(x1,y1,x2,y2)` avec fin exclusive. Un polygone produit son rectangle englobant, sans masque. La CLI ?crit des PNG et un JSON contenant ID, bo?te et chemin ; elle ne fournit ni classe ni score.

**Aya** int?grera ses fonctions HOG et LBP en consommant les `spot.image` dans cet ordre. Elle documentera les conversions couleur/niveaux de gris et les param?tres, et appliquera les m?mes op?rations qu'? l'entra?nement. Le d?coupage actuel et les crops COCO d'entra?nement ayant des cadrages diff?rents, ce contrat doit ?tre valid? avant usage.

**Malak** fournira un mod?le d?j? entra?n? et son normaliseur ajust? sur Train uniquement, id?alement r?unis dans le m?me pipeline de pr?diction. Elle appliquera ce pipeline aux caract?ristiques extraites pour chaque `spot.id`, puis transmettra les seules classes r?ellement produites ? `attach_predictions(spots, classes_par_id)`. Le mapping doit couvrir exactement les ID ; les valeurs autoris?es sont `0` libre et `1` occup?e. Le r?sultat contient ID, image, bo?te et classe ; aucun score n'est cr??. Validation sert au choix des param?tres, Test reste r?serv? au bilan final. Aucun HOG, LBP ou SVM n'est impl?ment? ici.
