"""Browser checks for a locally running Streamlit server on port 8505."""
from pathlib import Path
import cv2
import numpy as np
from playwright.sync_api import sync_playwright

OUT = Path('artifacts/redesign_screenshots')
OUT.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
    for width, height in [(1366, 768), (1920, 1080)]:
        page = browser.new_page(viewport={'width': width, 'height': height}, accept_downloads=True)
        page.goto('http://127.0.0.1:8505', wait_until='networkidle', timeout=60000)
        page.get_by_role('button', name='Nouvelle analyse').wait_for(timeout=30000)
        for label in ['Vue d’ensemble', 'Analyser', 'Historique', 'Aide']:
            page.get_by_text(label, exact=True).first.click()
            if label == 'Analyser':
                page.get_by_role('button', name='Analyser le parking').wait_for(timeout=30000)
                page.locator('[data-testid="stImage"] img').first.wait_for(timeout=30000)
                page.wait_for_function("() => [...document.querySelectorAll('[data-testid=stImage] img')].every(i => i.complete && i.naturalWidth > 0)", timeout=30000)
            page.wait_for_timeout(2000)
            assert page.locator('[data-testid="stException"]').count() == 0
            page.screenshot(path=str(OUT / f'{width}_{label.replace(" ", "_")}.png'))
            print(width, label, 'OK', flush=True)
        page.close()
    page = browser.new_page(viewport={'width':1366,'height':768}, accept_downloads=True)
    page.goto('http://127.0.0.1:8505', wait_until='networkidle')
    page.get_by_text('Analyser', exact=True).first.click()
    page.get_by_role('button', name='Photo 2', exact=True).click()
    page.get_by_role('button', name='Analyser le parking').click()
    page.get_by_text('Analyse terminée.', exact=True).first.wait_for(timeout=90000)
    page.get_by_text('Résultat de l’analyse').scroll_into_view_if_needed()
    page.screenshot(path=str(OUT / '1366_resultat.png'))
    assert page.get_by_test_id('stMetricValue').first.inner_text() == '9'
    with page.expect_download() as downloaded:
        page.get_by_role('button', name='Télécharger le résultat').click()
    assert downloaded.value.suggested_filename == 'smartparking-resultat.png'
    page.get_by_text('Historique', exact=True).first.click()
    page.get_by_text('Consulter le résultat', exact=True).first.click()
    page.get_by_text('Consulter le résultat', exact=True).first.scroll_into_view_if_needed()
    page.screenshot(path=str(OUT / '1366_historique_avec_resultat.png'))
    with page.expect_download() as downloaded:
        page.get_by_role('button', name='Télécharger le résultat').first.click()
    assert downloaded.value.suggested_filename.endswith('.png')
    page.get_by_text('Vue d’ensemble', exact=True).first.click()
    page.get_by_text('Occupation du parking').wait_for(timeout=30000)
    page.wait_for_timeout(1500)
    page.screenshot(path=str(OUT / '1366_vue_avec_resultat.png'))
    page.get_by_text('Analyser', exact=True).first.click()
    page.get_by_text('Analyse terminée.', exact=True).first.wait_for(timeout=30000)
    page.get_by_label('Zone surveillée').click()
    page.get_by_text('Zone élargie · 28 places', exact=True).last.click()
    page.get_by_text('Résultat de l’analyse', exact=True).wait_for(state='hidden', timeout=30000)
    page.get_by_role('button', name='Analyser le parking').click()
    page.get_by_text('Analyse terminée.', exact=True).first.wait_for(timeout=90000)
    assert page.get_by_test_id('stMetricValue').first.inner_text() == '28'
    page.get_by_text('Importer une photo', exact=True).click()
    image = cv2.imencode('.png', np.zeros((720,1280,3), dtype='uint8'))[1].tobytes()
    page.locator('input[type=file]').set_input_files({'name':'incompatible.png','mimeType':'image/png','buffer':image})
    page.get_by_role('button', name='Analyser le parking').click()
    page.get_by_text('Cette photo ne correspond pas au parking configuré', exact=False).wait_for(timeout=90000)
    assert not page.get_by_text('Résultat de l’analyse', exact=True).count()
    page.locator('input[type=file]').set_input_files({'name':'vide.png','mimeType':'image/png','buffer':b''})
    page.get_by_text('Cette photo est vide.', exact=False).wait_for(timeout=30000)
    assert not page.get_by_text('Résultat de l’analyse', exact=True).count()
    assert not page.locator('[data-testid="stException"]').count()
    large = browser.new_page(viewport={'width':1920, 'height':1080})
    large.goto('http://127.0.0.1:8505', wait_until='networkidle')
    large.get_by_text('Analyser', exact=True).first.click()
    large.get_by_role('button', name='Analyser le parking').click()
    large.get_by_text('Analyse terminée.', exact=True).first.wait_for(timeout=90000)
    large.get_by_text('Résultat de l’analyse').scroll_into_view_if_needed()
    large.screenshot(path=str(OUT / '1920_resultat.png'))
    assert large.get_by_test_id('stMetricValue').first.inner_text() == '9'
    print('Analyses, 9/28 places, refus, historique et téléchargements : OK', flush=True)
    browser.close()
