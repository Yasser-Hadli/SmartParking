"""Exercise the local web workflow against a server with a disposable history."""
from pathlib import Path
import cv2
import numpy as np
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
    page = browser.new_page(viewport={'width': 1366, 'height': 768}, accept_downloads=True)
    page.goto('http://localhost:8502', wait_until='networkidle')
    page.get_by_text('Analyse intelligente', exact=True).first.click()
    page.get_by_role('button', name='Analyser le parking').click()
    page.get_by_text('Image compatible · analyse terminée').wait_for(timeout=90000)
    print('analysis OK', flush=True)
    page.get_by_role('button', name='Exporter le rapport JSON').wait_for(timeout=30000)
    page.wait_for_timeout(1500)
    page.evaluate('window.scrollTo(0, 0)')
    page.screenshot(path='artifacts/streamlit_screenshots/1366_analyse_resultat.png', full_page=True)
    page.get_by_text('Après · image analysée').scroll_into_view_if_needed()
    page.screenshot(path='artifacts/streamlit_screenshots/1366_comparaison.png')
    for label, filename in [('Exporter le rapport JSON', 'analyse.json'), ('Exporter les places CSV', 'places.csv'), ('Télécharger l’image PNG', 'smartparking_analyse.png')]:
        with page.expect_download() as info:
            page.get_by_role('button', name=label, exact=True).first.click()
        assert info.value.suggested_filename == filename
    print('download OK', flush=True)
    page.get_by_text('Historique', exact=True).first.click()
    page.get_by_text('Compatible ·', exact=False).first.wait_for(timeout=30000)
    print('history OK', flush=True)
    page.get_by_text('Dashboard', exact=True).first.click()
    page.get_by_text('Image compatible · analyse terminée').wait_for(timeout=30000)
    page.get_by_text('Analyse intelligente', exact=True).first.click()
    page.get_by_text('Image compatible · analyse terminée').wait_for(timeout=30000)
    print('dashboard and session OK', flush=True)
    page.get_by_text('Importer une image', exact=True).click()
    invalid = cv2.imencode('.png', np.zeros((720, 1280, 3), dtype='uint8'))[1].tobytes()
    page.locator('input[type=file]').set_input_files({'name':'invalide.png', 'mimeType':'image/png', 'buffer':invalid})
    page.get_by_role('button', name='Analyser le parking').click()
    page.get_by_text('Image incompatible ·', exact=False).wait_for(timeout=90000)
    assert page.locator('[data-testid="stException"]').count() == 0
    print('rejection OK', flush=True)
    page.screenshot(path='artifacts/streamlit_screenshots/1366_refus.png', full_page=True)
    page.get_by_text('À propos', exact=True).first.click()
    page.get_by_text('Analyse intelligente', exact=True).first.click()
    page.get_by_text('Image incompatible ·', exact=False).wait_for(timeout=30000)
    print('uploaded image retained OK', flush=True)
    browser.close()
