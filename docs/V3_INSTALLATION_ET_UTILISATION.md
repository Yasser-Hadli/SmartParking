# SmartParking V3 — installation sous Windows et guide d'utilisation

Voir aussi : [rapport technique V3](V3_RAPPORT.md) · [dossier de soutenance](V3_SOUTENANCE.md).
Toutes les commandes utilisent le Python de l'environnement virtuel : `.\.venv\Scripts\python.exe`.

## 1. Installation (une seule fois)

Prérequis : Windows 10 ou 11, **Python 3.11** (installé depuis python.org, case « Add python.exe to PATH » cochée).
Aucune carte graphique ni connexion Internet n'est nécessaire pour utiliser l'application.

Dans PowerShell, depuis le dossier du projet :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q          # vérification : tous les tests doivent passer
```

Tkinter (l'interface) est fourni avec Python sous Windows : rien d'autre à installer. Pillow n'est pas utilisé.

## 2. Lancer l'application

- **Double-clic sur `SmartParking.bat`** à la racine du projet, ou
- `.\.venv\Scripts\python.exe -m smartparking.app_smartparking`

L'application vérifie au démarrage l'intégrité du modèle (empreintes SHA-256 du modèle, du fond vide, de
l'image de référence et de la configuration). Si un fichier manque ou a été modifié, la page d'accueil
affiche « MODÈLE V3 INDISPONIBLE » et aucune analyse V3 n'est possible. Les fichiers de V1 sont vérifiés
séparément (empreinte de `models/svm_pipeline.joblib`) : leur absence n'empêche pas la V3 de fonctionner.

## 3. Utilisation

1. **Page d'accueil** : présentation, état du système (« SYSTÈME PRÊT »), bouton **DÉMARRER L'ANALYSE**.
2. **Choisir une image** : liste des images de démonstration (`demo_images/v3/`) ou **IMPORTER…** (JPG/PNG).
3. **ANALYSER** : l'analyse tourne en arrière-plan (barre de progression), l'interface reste réactive.
4. **Lire le résultat** :
   - cartes **Libres / Occupées / Incertaines / Non analysées** et **taux d'occupation** (calculé sur les places
     décidées, libres + occupées) ; détail séparé places vérifiées / estimées ;
   - image : vert = libre, rouge = occupée, jaune = incertaine, gris = non analysée ; **trait plein** = géométrie
     vérifiée (XML officiel), **pointillés** = géométrie estimée ;
   - **survol** d'une place : numéro, état, score ; **clic** : fiche détaillée avec la vignette 96×96 analysée ;
   - bandeau sous l'image : image acceptée et recalée, avertissements de qualité, ou **motif de refus**.
5. **ENREGISTRER** : image annotée (PNG) + rapport complet (JSON) dans le dossier choisi (`artifacts/` par défaut).

**Mode diagnostic** (case décochée par défaut) : analyse une image dont le cadrage est refusé, avec un cadre rouge
et un avertissement. À n'utiliser que pour montrer *pourquoi* le contrôle existe. La case s'applique aux deux
versions ; la cocher ou la décocher efface les résultats affichés.

### Choisir la version : V3, V1 ou comparaison

Trois boutons dans l'en-tête, **V3 · 256 RÉGIONS** étant sélectionné au démarrage :

| Bouton | Pipeline exécuté | Ce qui est affiché |
|---|---|---|
| **V3 · 256 RÉGIONS** | `pipeline_v3.analyse` (modèle `models/v3/`) | comportement décrit ci-dessus |
| **V1 · 100 PLACES** | le vrai pipeline V1 : `demo_predict.classify_frame`, `configs/parking_auto.json`, `models/svm_pipeline.joblib` (via `smartparking/v1_vue.py`, qui ne modifie rien) | 100 rectangles vert / rouge ; « Incertaines » et « Non analysées » valent « — (non prévu par V1) » ; taux calculé sur 100 places |
| **COMPARER V1 / V3** | les deux, sur la même image | les deux images côte à côte, un tableau (périmètre, cadrage, compteurs, occupées sur P001–P100, taux, temps), le nombre de **désaccords** sur P001–P100 et, au clic, la fiche V1 + V3 d'une place |

Points à connaître :
- **Prétraitement différent** : V1 réduit l'image en 640×640 (format de ses données d'entraînement, comme dans
  l'évaluation Test), contrôle le cadrage sans recalage (dérive ≤ 4 px) et découpe des rectangles ; V3 garde
  l'image 1280×720, la recale et découpe des polygones avec un masque elliptique. Les rectangles V1 sont remis à
  l'échelle de l'image uniquement pour l'affichage.
- **Refus V1** : le contrôle de cadrage V1 est strict et refuse aussi des images de la bonne caméra (sur les images
  de démonstration réelles, il n'accepte que 01 et 05). Ces images n'ont servi à l'entraînement ni de V1 ni de V3. Un refus est affiché avec sa raison et **aucune prédiction
  V1** ; en comparaison, le panneau V1 indique « IMAGE REFUSÉE ».
- **Un désaccord n'est pas une erreur** : l'application ne lit aucune annotation, elle ne sait pas quelle version a
  raison. La seule comparaison de performance valable est l'évaluation Test commune (`docs/V3_EVALUATION_TEST.md`),
  rappelée dans le panneau de détail.
- Si les fichiers V1 manquent ou ne correspondent pas à leur empreinte, seuls les boutons V1 et COMPARER sont
  désactivés : la V3 fonctionne normalement.
- **ENREGISTRER** suit le mode affiché : en comparaison, une image côte à côte et un JSON contenant les deux
  rapports et la liste des désaccords.

## 4. Commandes de reproduction (développeurs)

Les données brutes PKLot (images 1280×720 et XML, licence CC BY 4.0, Almeida et al. 2015) sont hors dépôt,
par exemple dans `C:\Users\<vous>\Datasets\PKLot\`. Ces commandes ne lisent que les dates Train/Validation.
L'évaluation unique sur le Test (`smartparking.evaluation_test`) a déjà été faite : le script refuse de se
relancer tant que `docs/figures/v3/evaluation_test.json` existe.

```powershell
$P = "C:\Users\<vous>\Datasets\PKLot"
# géométrie des 256 régions (audit et correction automatiques)
.\.venv\Scripts\python.exe -m smartparking.geometrie_v3 --images-root $P\extrait\PKLot\PKLot\PUCPR --xml-root $P\xml_train_valid --cache $P\cache_v3
# expériences Phase 3 (Train -> Validation)
.\.venv\Scripts\python.exe -m smartparking.experiences_v3 --images-root $P\extrait\PKLot\PKLot\PUCPR --xml-root $P\xml_train_valid --cache $P\cache_v3
# modèle gelé (refuse d'écraser un modèle existant)
.\.venv\Scripts\python.exe -m smartparking.entrainement_v3 --images-root $P\extrait\PKLot\PKLot\PUCPR --xml-root $P\xml_train_valid --cache $P\cache_v3
# scénario de démonstration complet (résultats dans artifacts/demo_v3/) ; --xml-root ajoute le contrôle
# des 100 places vérifiées des images réelles contre les XML officiels (dates Validation)
.\.venv\Scripts\python.exe -m smartparking.demo_v3 scenario --xml-root $P\xml_train_valid
# rapport PDF final (docs/RAPPORT_FINAL_SMARTPARKING.pdf) à partir des documents Markdown et des résultats ;
# nécessite Chrome ou Edge installé (chemin imposable par la variable SMARTPARKING_CHROME)
.\.venv\Scripts\python.exe -m smartparking.rapport_pdf
```

## 5. Problèmes fréquents

| Symptôme | Cause | Solution |
|---|---|---|
| « MODÈLE V3 INDISPONIBLE » | fichier de `models/v3/` ou `configs/parking_v3_256.json` absent ou modifié | restaurer les fichiers depuis git (`git checkout -- models/v3 configs/parking_v3_256.json`) |
| Boutons **V1** et **COMPARER** grisés | fichier V1 absent ou différent de son empreinte (`models/svm_pipeline.joblib`, `models/model_info.json`, `configs/parking_auto.json`) | restaurer ces fichiers depuis git ; la V3 reste utilisable |
| « IMAGE REFUSÉE PAR V1 — CADRAGE » | contrôle de cadrage V1 strict (640×640, sans recalage) | comportement d'origine de V1, pas une panne |
| « IMAGE REFUSÉE — CADRAGE DIFFÉRENT » | image d'une autre caméra, ou caméra déplacée | normal : le système ne sait analyser que la caméra de référence |
| « IMAGE REFUSÉE — FORMAT » | image trop petite ou proportions autres que 16:9 / carré | utiliser une image de la caméra |
| Interface minuscule ou floue | mise à l'échelle Windows | l'application adapte ses tailles à l'échelle Windows (testée à 150 % sur un écran 1920×1080) ; redémarrer après un changement d'échelle |
