# Interface SmartParking AI

L'interface de soutenance démarre en mode UFPR04 et fonctionne localement. Elle conserve le moteur et les contrôles d'intégrité existants. Seules les 28 places centrales encadrées sont surveillées. Les autres versions sont accessibles par **Modes avancés** dans la page d'analyse.

```powershell
# Installation des dépendances si nécessaire
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Démarrage
.\.venv\Scripts\python.exe -m smartparking.app_smartparking
```

Choisir **Analyse intelligente**, sélectionner ou importer une image, puis lancer l'analyse. Un clic sur une image ouvre son agrandissement ; les boutons `+` et `−` règlent le zoom et un glisser déplace l'image. Le contrôle de caméra reste actif. Une image refusée ne produit pas de compteurs ou de prédictions.

Les analyses et leurs miniatures sont stockées dans `artifacts/historique_smartparking/`. La page **Historique des analyses** permet de consulter une entrée et de l'exporter en ZIP : bilan JSON, miniature et image annotée pour une analyse acceptée. Les valeurs du tableau de bord proviennent de la dernière analyse ; la page des performances utilise le rapport UFPR04 enregistré et indique sa portée. La comparaison HOG/LBP provient d'une étude historique sur vignettes, avec un protocole différent.

Les captures de vérification des cinq pages aux formats 1366 × 768 et 1920 × 1080, ainsi qu'une capture d'image refusée, sont dans `artifacts/captures_smartparking_ai/`. Elles montrent des résultats issus d'analyses réelles. Une fois les dépendances et fichiers du projet installés, aucune connexion Internet n'est nécessaire pour l'interface et l'analyse UFPR04.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_app_premium.py tests/test_app_smartparking.py tests/test_pipeline_ufpr04.py tests/test_pipeline_v3.py -q
```
