"""Experimental presentation scopes over the verified, unchanged UFPR04 model.

Inference and camera alignment always use the complete original model. Scoping
is applied only to the resulting predictions, never to the alignment mask.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from smartparking import pipeline_ufpr04 as U, pipeline_v3 as P

CONFIG = U.ROOT / 'configs/parking_ufpr04_secteurs_experimental.json'
ALL = 'Toutes les 28 places configurées'


def load_config(path: Path = CONFIG):
    original_bytes = U.CONFIG.read_bytes()
    original = json.loads(original_bytes)
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    if cfg.get('origine_sha256') != hashlib.sha256(original_bytes).hexdigest():
        raise ValueError('La configuration UFPR04 originale a changé ; vérifiez la configuration expérimentale.')
    if cfg.get('reference') != original['reference'] or cfg.get('regions') != original['regions']:
        raise ValueError('La configuration expérimentale doit conserver exactement les régions originales.')
    original_ids = {p['id'] for p in original['regions']}
    seen = set()
    for sector in cfg.get('secteurs', []):
        ids = sector.get('regions', [])
        if not sector.get('nom') or sector['nom'] == ALL or sector['nom'] in seen or not ids or len(ids) != len(set(ids)) or not set(ids) <= original_ids:
            raise ValueError('Secteur expérimental invalide.')
        seen.add(sector['nom'])
    return cfg


def names(cfg):
    return [ALL] + [sector['nom'] for sector in cfg['secteurs']]


def scope(result, cfg, name):
    if name not in names(cfg):
        raise ValueError('Secteur inconnu.')
    if name == ALL or result.statut != 'analysee':
        return result
    ids = set(next(s['regions'] for s in cfg['secteurs'] if s['nom'] == name))
    selected = [place for place in result.places if place.id in ids]
    if {p.id for p in selected} != ids:
        raise ValueError('Les places du secteur ne correspondent pas au résultat du modèle.')
    return replace(result, places=selected)


def render(result, name, show_ids=False):
    """Dim the outside; only the individual polygons define the monitored zone."""
    annotated = P.render(result, show_ids=show_ids)
    if name == ALL or result.statut != 'analysee':
        return annotated
    mask = np.zeros(annotated.shape[:2], dtype=np.uint8)
    for place in result.places:
        cv2.fillPoly(mask, [np.rint(place.polygon).astype(np.int32)], 255)
    dim = cv2.convertScaleAbs(annotated, alpha=0.36)
    dim[mask != 0] = annotated[mask != 0]
    # Keep the outline visible even when its stroke straddles the mask edge.
    for place in result.places:
        cv2.polylines(dim, [np.rint(place.polygon).astype(np.int32)], True, P.COLORS[place.etat], 2, cv2.LINE_AA)
    return dim
