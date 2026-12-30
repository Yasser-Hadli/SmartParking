"""Browser smoke test against an isolated server on port 8504."""
import sqlite3
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

db_path = Path('artifacts/galerie_test/history.sqlite3')

def count():
    with sqlite3.connect(db_path) as db:
        return db.execute('select count(*) from analyses').fetchone()[0]

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
    page = browser.new_page(viewport={'width': 1366, 'height': 768})
    page.goto('http://127.0.0.1:8504', wait_until='networkidle')
    page.get_by_text('Démonstration', exact=True).first.click()
    page.get_by_text('Galerie présélectionnée : 10 images', exact=False).wait_for(timeout=30000)
    page.get_by_role('button', name='Analyser', exact=True).wait_for(timeout=30000)
    before = count() if db_path.exists() else 0
    page.get_by_role('button', name='Analyser', exact=True).click()
    page.get_by_text('Analyse réalisée sur l’image complète', exact=False).wait_for(timeout=90000)
    assert page.get_by_test_id('stMetricValue').first.inner_text() == '9'
    page.get_by_text('Secteur surveillé · vue agrandie').scroll_into_view_if_needed()
    page.screenshot(path='docs/figures/ufpr04_secteurs/galerie_finale.png')
    assert count() == before + 1
    page.get_by_role('button', name='Analyser', exact=True).click()
    deadline = time.monotonic() + 90
    while count() < before + 2 and time.monotonic() < deadline:
        time.sleep(0.5)
    assert count() == before + 2
    page.get_by_text('Analyse réalisée sur l’image complète', exact=False).first.wait_for(timeout=90000)
    page.get_by_role('button', name='02 ·', exact=False).click()
    page.wait_for_timeout(1000)
    assert not page.get_by_text('Analyse réalisée sur l’image complète', exact=False).count()
    assert not page.locator('[data-testid="stException"]').count()
    print('Gallery, crop, sector counts, repeated real inference and selection: OK')
    browser.close()
