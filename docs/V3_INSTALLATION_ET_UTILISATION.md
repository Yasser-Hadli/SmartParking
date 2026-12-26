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
affiche « MODÈLE INDISPONIBLE » et aucune analyse n'est possible.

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
et un avertissement. À n'utiliser que pour montrer *pourquoi* le contrôle existe.

## 4. Commandes de reproduction (développeurs)

Les données brutes PKLot (images 1280×720 et XML, licence CC BY 4.0, Almeida et al. 2015) sont hors dépôt,
par exemple dans `C:\Users\<vous>\Datasets\PKLot\`. Seules les dates Train/Validation sont lues.

```powershell
$P = "C:\Users\<vous>\Datasets\PKLot"
# géométrie des 256 places (audit et correction automatiques)
.\.venv\Scripts\python.exe -m smartparking.geometrie_v3 --images-root $P\extrait\PKLot\PKLot\PUCPR --xml-root $P\xml_train_valid --cache $P\cache_v3
# expériences Phase 3 (Train -> Validation)
.\.venv\Scripts\python.exe -m smartparking.experiences_v3 --images-root $P\extrait\PKLot\PKLot\PUCPR --xml-root $P\xml_train_valid --cache $P\cache_v3
# modèle gelé (refuse d'écraser un modèle existant)
.\.venv\Scripts\python.exe -m smartparking.entrainement_v3 --images-root $P\extrait\PKLot\PKLot\PUCPR --xml-root $P\xml_train_valid --cache $P\cache_v3
# scénario de démonstration complet (résultats dans artifacts/demo_v3/) ; --xml-root ajoute le contrôle
# des 100 places vérifiées des images réelles contre les XML officiels (dates Validation)
.\.venv\Scripts\python.exe -m smartparking.demo_v3 scenario --xml-root $P\xml_train_valid
```

## 5. Problèmes fréquents

| Symptôme | Cause | Solution |
|---|---|---|
| « MODÈLE INDISPONIBLE » | fichier de `models/v3/` ou `configs/parking_v3_256.json` absent ou modifié | restaurer les fichiers depuis git (`git checkout -- models/v3 configs/parking_v3_256.json`) |
| « IMAGE REFUSÉE — CADRAGE DIFFÉRENT » | image d'une autre caméra, ou caméra déplacée | normal : le système ne sait analyser que la caméra de référence |
| « IMAGE REFUSÉE — FORMAT » | image trop petite ou proportions autres que 16:9 / carré | utiliser une image de la caméra |
| Interface minuscule ou floue | mise à l'échelle Windows | l'application gère 100 % à 175 % ; redémarrer après un changement d'échelle |
