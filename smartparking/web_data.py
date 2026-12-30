"""Local persistence and model-independent helpers for the web interface."""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from smartparking import pipeline_v3 as P

ROOT = P.ROOT
HISTORY = Path(os.environ.get("SMARTPARKING_WEB_HISTORY", ROOT / "artifacts" / "streamlit" / "history.sqlite3"))


def signature():
    paths = [ROOT / 'configs/parking_ufpr04.json', ROOT / 'configs/parking_ufpr04_secteurs_experimental.json', ROOT / 'configs/parking_v3_256.json',
             *sorted((ROOT / 'models/ufpr04').glob('*')), *sorted((ROOT / 'models/v3').glob('*'))]
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths if p.is_file())


def decode(data):
    """Apply EXIF orientation while preserving inference resolution."""
    with Image.open(BytesIO(data)) as img:
        return cv2.cvtColor(np.array(ImageOps.exif_transpose(img).convert('RGB')), cv2.COLOR_RGB2BGR)


def thumbnail(data, size=(240, 135)):
    with Image.open(BytesIO(data)) as img:
        img.draft('RGB', size)
        img = ImageOps.exif_transpose(img).convert('RGB')
        img.thumbnail(size)
        out = BytesIO()
        img.save(out, format='JPEG', quality=78)
        return out.getvalue()


def connect():
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(HISTORY, timeout=15)
    db.execute('CREATE TABLE IF NOT EXISTS analyses (id INTEGER PRIMARY KEY, date TEXT NOT NULL, source TEXT NOT NULL, report TEXT NOT NULL, thumbnail BLOB)')
    columns = {row[1] for row in db.execute('PRAGMA table_info(analyses)')}
    if 'result_image' not in columns:
        try:
            db.execute('ALTER TABLE analyses ADD COLUMN result_image BLOB')
        except sqlite3.OperationalError:
            if 'result_image' not in {row[1] for row in db.execute('PRAGMA table_info(analyses)')}:
                raise
    return db


def save(report, source, image_bytes, result_image=None):
    with closing(connect()) as db, db:
        db.execute('INSERT INTO analyses(date, source, report, thumbnail, result_image) VALUES (?, ?, ?, ?, ?)',
                   (datetime.now().isoformat(timespec='seconds'), source,
                    json.dumps(report, ensure_ascii=False), thumbnail(image_bytes), result_image))


def history():
    with closing(connect()) as db:
        rows = db.execute('SELECT id, date, source, report, thumbnail, result_image FROM analyses ORDER BY id DESC').fetchall()
    return [dict(id=i, date=d, source=s, report=json.loads(r), thumbnail=t, result_image=img) for i, d, s, r, t, img in rows]


def png(image):
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise ValueError("Impossible d'encoder l'image.")
    return encoded.tobytes()
