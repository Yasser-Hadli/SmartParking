@echo off
rem Lance l'application SmartParking V3 (double-clic). Aucun terminal a manipuler.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo L'environnement .venv est introuvable.
    echo Voir docs\V3_INSTALLATION_ET_UTILISATION.md, section Installation.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m smartparking.app_smartparking
