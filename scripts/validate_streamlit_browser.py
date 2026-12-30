"""Optional browser smoke check; requires Playwright and a locally installed Edge."""
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts' / 'streamlit_screenshots'
OUT.mkdir(parents=True, exist_ok=True)
pages = ['Accueil', 'Dashboard', 'Analyse intelligente', 'Historique', 'Performances du modèle', 'À propos']

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
    for width, height in [(1366, 768), (1920, 1080)]:
        page = browser.new_page(viewport={'width': width, 'height': height}, device_scale_factor=1)
        page.goto('http://localhost:8501', wait_until='networkidle', timeout=60000)
        page.get_by_text('Le stationnement,', exact=False).wait_for(timeout=60000)
        for label in pages:
            page.get_by_text(label, exact=True).first.click()
            if label == 'Analyse intelligente':
                page.get_by_role('button', name='Analyser le parking').wait_for(timeout=30000)
            page.wait_for_timeout(2000)
            errors = page.locator('[data-testid="stException"]')
            if errors.count():
                raise RuntimeError(f'{label}: {errors.first.inner_text()}')
            page.screenshot(path=str(OUT / f'{width}_{pages.index(label)}.png'), full_page=True)
            print(width, label, 'OK', flush=True)
        page.close()
    browser.close()
