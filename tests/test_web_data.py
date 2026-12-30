import json
import sqlite3

import cv2
import numpy as np
import pytest

from smartparking import web_data


def test_history_roundtrip_and_rejection(tmp_path, monkeypatch):
    monkeypatch.setattr(web_data, 'HISTORY', tmp_path / 'history.sqlite3')
    ok, buf = cv2.imencode('.png', np.zeros((180, 320, 3), dtype=np.uint8))
    assert ok
    report = {'statut': 'rejetee', 'message': 'Image incompatible', 'places': [], 'bilan': None}
    web_data.save(report, 'incompatible.png', buf.tobytes())
    entry = web_data.history()[0]
    assert entry['report'] == report
    assert entry['source'] == 'incompatible.png'
    assert entry['thumbnail']


def test_decode_empty_rejected():
    with pytest.raises(Exception):
        web_data.decode(b'')


def test_history_upgrades_existing_database_and_stores_result(tmp_path, monkeypatch):
    db_path = tmp_path / 'old.sqlite3'
    with sqlite3.connect(db_path) as db:
        db.execute('CREATE TABLE analyses (id INTEGER PRIMARY KEY, date TEXT NOT NULL, source TEXT NOT NULL, report TEXT NOT NULL, thumbnail BLOB)')
        db.execute('INSERT INTO analyses(date, source, report) VALUES (?, ?, ?)', ('2026-01-01', 'old.jpg', '{}'))
    monkeypatch.setattr(web_data, 'HISTORY', db_path)
    assert web_data.history()[0]['result_image'] is None
    ok, buf = cv2.imencode('.png', np.zeros((180, 320, 3), dtype=np.uint8))
    assert ok
    web_data.save({'statut': 'analysee'}, 'new.png', buf.tobytes(), result_image=b'result')
    rows = web_data.history()
    assert rows[0]['result_image'] == b'result'
    assert rows[1]['source'] == 'old.jpg'
