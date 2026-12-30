# SmartParking AI

L'interface de soutenance démarre par défaut sur les 28 places centrales de la caméra UFPR04 :

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m smartparking.app_smartparking
```

Consulter [le guide de l'interface](docs/INTERFACE_SMARTPARKING_AI.md) pour l'historique, les exports, les modes avancés et les captures. Les zones hors des contours ne sont pas surveillées. Après installation des dépendances et des fichiers du projet, l'analyse fonctionne hors ligne.

## Démarrage et protocole historiques

Après publication des changements préparés sur `dev`, le dépot contient les **18 000 vignettes expérimentales** et six images de démonstration. Aucun téléchargement de PKLot n'est n"cessaire pour commencer. Sous Windows, avec Git et Python 3.11 :

```powershell
git clone --branch dev --single-branch https://github.com/Yasser-Hadli/SmartParking.git
Set-Location SmartParking
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m smartparking.verify_experiment
.\.venv\Scripts\python.exe -m pytest -q
```

Le controle ouvre chaque image et vérifie les 18 000 chemins uniques, les dimensions 96 x 96 et les quotas : Train 6 000 libres et 6 000 occupées ; Validation (`valid`) et Test 1 500 de chaque classe. `0` signifie **libre**, `1` **occupée**. Les chemins de `data/experiment_v1/manifest.csv` sont relatifs au dossier du manifeste ; ils pointent vers `data/processed/<split>/<classe>/...`. Les JPG sont lus en couleur, BGR `uint8` avec OpenCV. `data/experiment_v1/metadata_subset.csv` contient seulement les métadonnées de ces 18 000 vignettes.

Exemple portable de lecture, meme si le chemin Windows contient des accents :

```python
import csv
from pathlib import Path
import cv2
import numpy as np

manifest = Path('data/experiment_v1/manifest.csv')
with manifest.open(encoding='utf-8', newline='') as f:
    row = next(csv.DictReader(f))
image_path = (manifest.parent / row['filepath']).resolve()
image = cv2.imdecode(np.frombuffer(image_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
label, split = int(row['label']), row['split']
```

Aya peut lire ce manifeste pour développer HOG et LBP en conservant les splits. Malak peut utiliser les caractéristiques produites pour entrainer et normaliser a partir de Train uniquement, choisir les paramètres sur Validation et réserver Test ? l'évaluation finale. Aucun de ces algorithmes n'est fourni ici.

Pour la d?monstration des coordonn?es fixes, depuis la racine du clone :

```powershell
$DemoRoot = (Resolve-Path 'demo_images').Path
$Image1 = Join-Path $DemoRoot 'train\2012-09-12_06_05_16_jpg.rf.aa059af912ba1103c6fd330f06b04e3d.jpg'
$Image2 = Join-Path $DemoRoot 'train\2012-10-13_07_03_36_jpg.rf.6fe192258cf5caa5a3b45feff15cc183.jpg'
.\.venv\Scripts\python.exe -m smartparking.demo_fixed --dataset $DemoRoot --config configs\parking_auto.json --images $Image1 $Image2 --output artifacts\demo_clone
```

Choisir un nouveau dossier de sortie vide ? chaque ex?cution. Les contours sont des r?gions fixes, pas des pr?dictions ; leur validit? et la compatibilit? de cam?ra restent ? examiner. La configuration provient d'une image Train ; aucune annotation des images pr?sent?es n'est lue pendant la d?monstration. Voir [la livraison ?quipe](docs/LIVRAISON_EQUIPE.md).

Les sections historiques ci-dessous concernent la pr?paration compl?te et demandent s?par?ment le dataset original ; elles ne sont pas n?cessaires pour utiliser le jeu exp?rimental inclus.

---

# SmartParking — préparation des données (Yasser)

Préparation supervisée de vignettes de places PKLot à partir d'annotations COCO. Aucun entraînement, aucune extraction HOG/LBP et aucune prédiction ne sont réalisés ici. Les originaux sont lus sans modification.

## Environnement et commandes PowerShell

Depuis le dossier du projet, avec l'environnement existant :

```powershell
Set-Location 'C:\Users\user\SmartParking'
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m smartparking.prepare --dataset 'C:\Users\user\Desktop\Semestre 9 Anfa\Vision Artificielle' --output 'data\processed'
```

Le script utilise OpenCV, NumPy et pytest (pour les tests), déjà disponibles dans `.venv`. La sortie doit être un dossier vide, séparé du dataset d'origine : utiliser un autre chemin pour relancer, par exemple `--output 'data\processed_nouveau'`. Le traitement crée de nombreux fichiers et peut prendre longtemps. En cas d'interruption, la sortie est partielle et ne doit pas être considérée comme terminée ; relancer dans un nouveau dossier vide. Aucun dossier existant n'est effacé automatiquement.

## Format et méthode

Les trois fichiers `train/_annotations.coco.json`, `valid/_annotations.coco.json` et `test/_annotations.coco.json` fournissent `images`, `annotations` et `categories`. Le mapping est établi à partir des noms réellement présents : `space-empty` → `Libre`, `space-occupied` → `Occupée`. La catégorie parente `spaces` n'est pas une classe d'occupation ; toute catégorie annotée non reconnue provoque une erreur. Les identifiants d'image et d'annotation sont locaux à chaque split d'origine.

Le script vérifie les références d'image, les noms de fichiers, les catégories et les doublons exacts SHA-256. La date est extraite du début du nom (AAAA-MM-JJ), et non du champ COCO `date_captured`, qui paraît correspondre à l'export. Les journées sont affectées de façon déterministe à des ensembles approximativement 70/15/15 en nombre d'annotations, en tenant compte des classes. Les journées reliées par des fichiers strictement identiques sont regroupées. Chaque journée et chaque image source restent dans un seul ensemble. Le résultat vise la présence des deux classes dans chacun ; une erreur est levée si ce n'est pas le cas. Ce découpage n'est pas chronologique et ne démontre pas l'indépendance de scènes ou de journées voisines.

Chaque boîte `[x, y, largeur, hauteur]` est arrondie vers l'extérieur puis limitée aux dimensions réelles de l'image ; les boîtes invalides ou entièrement hors image sont ignorées et journalisées. Les vignettes sont redimensionnées à 96 × 96 pixels. Les coordonnées dans le CSV sont celles de la boîte COCO d'origine avant limitation ; les chemins sont relatifs au dossier de sortie. `NA` signifie que le site et l'identifiant physique de place ne sont pas disponibles ; ils ne sont pas déduits de la position de la boîte. `original_split` et `source_filename` permettent de retrouver l'image source avec `source_image_id`. `annotation_id` complète la traçabilité.

## Résultats

- `metadata.csv` : une ligne par vignette valide, avec classe, provenance, date, boîte et nouveau split.
- `train/`, `valid/`, `test/` : vignettes classées dans `libre/` et `occupee/`.
- `inspection.json` : chemins, schéma, catégories, comptes, correspondance JPG, dates, chevauchements des splits Roboflow et doublons exacts.
- `date_splits.json` : affectation des dates ; `summary.json` : comptes effectifs et couverture des dates.
- `preprocessing.log` : boîtes invalides ; `exemples_libre.jpg` et `exemples_occupee.jpg` : mosaïques.
- `annotations_verite_terrain.jpg` : boîtes COCO annotées sur une image source pour le contrôle qualité. **Il ne s'agit pas d'une prédiction.**

Les timestamps identiques sont comptés comme indices, pas automatiquement comme doublons : des caméras différentes peuvent partager un horodatage. SHA-256 ne détecte pas les images visuellement similaires, recadrées ou réencodées. Sans identification fiable de caméra/site ni identifiant physique de place, les risques de corrélation de scène persistent et les performances ne peuvent pas être interprétées comme une généralisation à un nouveau site. Les images d'une même journée sont gardées ensemble, mais des journées proches peuvent rester corrélées.

Pour la démonstration future, les coordonnées des places doivent être définies indépendamment des annotations de l'image test. Les bboxes COCO utilisées ici ne devront jamais servir de vérité terrain à l'inférence.

## Particularités observées dans cet export

L'inspection a trouvé 100 dates dans les noms de fichiers, dont 99 présentes dans plusieurs splits Roboflow. Les journées du 28 et du 29 décembre 2012 comprennent 274 images au total, sans aucune annotation ; elles figurent dans `date_splits.json` mais ne produisent aucune vignette ni ligne de métadonnées. Les vignettes couvrent donc 98 dates. Le dossier `data/processed_partial`, s'il est présent, est une sortie intermédiaire incomplète et ne doit pas servir à l'entraînement.

## Jeu expérimental pour Aya et Malak

Le manifeste équilibré, son protocole, les résultats et les commandes de reproduction sont décrits dans [docs/experiment_v1.md](docs/experiment_v1.md). Les chemins du manifeste pointent vers les fichiers existants de `data/processed`.

## Localisation manuelle pour une caméra fixe

Voir [docs/localisation.md](docs/localisation.md) pour comparer les images source, tracer des régions indépendantes de COCO et exécuter la démonstration sans prédiction.

## Configuration automatique des places

La procédure actuelle construit les régions fixes une seule fois à partir des annotations d'une image Train, sans dessin manuel ; voir [docs/localisation_automatique.md](docs/localisation_automatique.md). Le JSON manuel existant est conservé séparément.

## Livraison à l'équipe

Voir [docs/LIVRAISON_EQUIPE.md](docs/LIVRAISON_EQUIPE.md) pour les interfaces, la portabilité des 18 000 vignettes et les contrôles à reprendre avant la démonstration.

## SmartParking V3 (256 régions)

Installation et lancement : [docs/V3_INSTALLATION_ET_UTILISATION.md](docs/V3_INSTALLATION_ET_UTILISATION.md) ·
rapport technique : [docs/V3_RAPPORT.md](docs/V3_RAPPORT.md) · soutenance : [docs/V3_SOUTENANCE.md](docs/V3_SOUTENANCE.md) · évaluation finale V1/V2/V3 sur le Test : [docs/V3_EVALUATION_TEST.md](docs/V3_EVALUATION_TEST.md) ·
rapport final PDF : [docs/RAPPORT_FINAL_SMARTPARKING.pdf](docs/RAPPORT_FINAL_SMARTPARKING.pdf).
V1 et V2 restent inchangées.
# Interface web Streamlit

Depuis la racine du projet, après activation de l'environnement Python :

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

L'interface s'ouvre sur `http://localhost:8501`. Elle fonctionne localement après installation et utilise le pipeline UFPR04 existant, ses vérifications d'intégrité et son contrôle de cadrage. L'interface Tkinter reste disponible selon les instructions ci-dessous. Le modèle et les données de référence ne sont pas modifiés.

L'historique Streamlit est enregistré dans `artifacts/streamlit/history.sqlite3`, séparément de celui de Tkinter. La variable d'environnement `SMARTPARKING_WEB_HISTORY` permet de choisir un autre fichier SQLite. Les nouvelles analyses acceptées conservent leur image de résultat pour consultation et téléchargement ; les entrées plus anciennes restent accessibles mais leur image de résultat n'a pas été conservée. Les analyses refusées sont conservées sans prédiction. Le taux d'occupation est le rapport entre les places occupées et les places classées (occupées ou libres), hors places incertaines ou non analysées.

Le choix **Zone surveillée** permet d'afficher le secteur P001–P009 ou la zone de 28 places. Il s'appuie sur les mêmes prédictions et ne représente pas une extension des places configurées. Les limites de couverture, la configuration et les comparaisons sont détaillées dans [docs/ufpr04_secteurs.md](docs/ufpr04_secteurs.md).

La page **Analyser** propose dix images de démonstration présélectionnées. Elles sont analysées à chaque clic et recadrées lorsque le secteur de neuf places est choisi. La sélection, ses limites et le rapport séparé comprenant erreurs et refus sont décrits dans [docs/galerie_finale.md](docs/galerie_finale.md).

Le modèle est chargé une fois par processus Streamlit ; toute modification de la configuration ou des fichiers du modèle invalide ce cache. Les résultats d'une analyse restent dans la session lors de la navigation, sans nouvelle inférence. Les images de démonstration sont réduites pour la galerie, tandis que l'image complète est utilisée pour l'inférence. Les métriques affichées proviennent des fichiers d'évaluation du projet ; l'étude comparative des descripteurs et l'évaluation UFPR04 ont des périmètres différents.

Mesures indicatives sur cette installation Windows, image `2012-12-08_07_30_02.jpg` : chargement et vérification du modèle 282 ms ; deux appels consécutifs du pipeline backend 3 285 ms et 3 070 ms, avec les mêmes prédictions. Ces mesures ponctuelles ne constituent pas un benchmark contrôlé ; la mise en cache évite de recharger le modèle et de relancer l'inférence pendant la navigation, sans modifier l'algorithme. Les temps d'analyse affichés dans l'application sont ceux mesurés par le backend pour chaque image.
