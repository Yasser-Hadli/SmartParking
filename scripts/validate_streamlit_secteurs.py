"""Smoke test on port 8503, with SMARTPARKING_WEB_HISTORY set to a test DB."""
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
    page = browser.new_page(viewport={'width': 1366, 'height': 768})
    page.goto('http://127.0.0.1:8503', wait_until='networkidle')
    page.get_by_text('Analyse intelligente', exact=True).first.click()
    page.get_by_label('Périmètre de surveillance').click()
    page.get_by_text('Rangée P001–P009', exact=True).last.click()
    page.get_by_role('button', name='Analyser le parking').click()
    page.get_by_text('Image compatible · analyse terminée').first.wait_for(timeout=90000)
    page.get_by_role('button', name='Exporter le rapport JSON').wait_for(timeout=30000)
    assert page.get_by_text('Périmètre : Rangée P001–P009').count()
    assert page.get_by_test_id('stMetricValue').first.inner_text() == '9'
    page.get_by_text('Après · image analysée').scroll_into_view_if_needed()
    page.screenshot(path='docs/figures/ufpr04_secteurs/streamlit_secteur.png')
    page.get_by_text('Dashboard', exact=True).first.click()
    page.get_by_text('Périmètre : Rangée P001–P009').wait_for(timeout=30000)
    assert page.get_by_test_id('stMetricValue').first.inner_text() == '9'
    page.get_by_text('Historique', exact=True).first.click()
    page.get_by_text('Périmètre : Rangée P001–P009').first.wait_for(timeout=30000)
    page.get_by_text('Analyse intelligente', exact=True).first.click()
    page.get_by_text('Image compatible · analyse terminée').first.wait_for(timeout=30000)
    page.get_by_label('Périmètre de surveillance').click()
    page.get_by_text('Toutes les 28 places configurées', exact=True).last.click()
    page.wait_for_timeout(1500)
    assert page.get_by_text('Image compatible · analyse terminée').count() == 0
    assert page.locator('[data-testid="stException"]').count() == 0
    print('Sector selection, inference, dashboard, history and scope invalidation: OK')
    browser.close()
