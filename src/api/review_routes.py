"""Local collective acceptance routes. Not an authenticated production service."""
import json
import hashlib
import os
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field, field_validator

from src.api.review_store import ReviewConflict, get_review_store

ROOT = Path(__file__).resolve().parents[2]
router = APIRouter(prefix='/api/v1/review', tags=['local human review'])
FAIRVIEW_FOLDER=ROOT/'artifacts/m5_mouhib_fairview_20261216'
FAIRVIEW_FRAMES=('1662418028_+00239.jpg','1662418088_+00299.jpg','1662418149_+00360.jpg')


class Decision(BaseModel):
    status: Literal['CONFIRMED', 'DISMISSED', 'PENDING_CONFIRMATION']
    reviewer: str = Field(min_length=2, max_length=120)
    reason: str = Field(min_length=3, max_length=2000)
    expected_revision: int = Field(ge=0, strict=True)

    @field_validator('reviewer', 'reason')
    @classmethod
    def clean(cls, value, info):
        value = value.strip()
        if len(value) < (3 if info.field_name == 'reason' else 2):
            raise ValueError('Une justification et un nom sont requis.')
        return value


@router.get('/capabilities')
def capabilities():
    weights = Path(os.environ.get('EMBERWATCH_DETECTOR_WEIGHTS', str(ROOT/'artifacts/m2_smoke_best.pt')))
    return dict(mode='local_collective_acceptance', authentication=False,
                detector_weights_present=weights.is_file(),
                persistence='SQLite local; human history preserved across restart',
                m5_acceptance='accepted_with_reservation_for_academic_demo',
                acceptance_source='Supervisor agreement reported by Achref, 2026-12-17',
                field_validated=False)


@router.get('/alerts')
def alerts(limit: int = Query(default=50, ge=1, le=200), store=Depends(get_review_store)):
    return store.list(limit)


@router.get('/examples/fairview/evidence')
def fairview_evidence():
    try:
        manifest=json.loads((FAIRVIEW_FOLDER/'evidence_receipt_20261217.json').read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise HTTPException(404, 'Réception des trois frames non installée.')
    if tuple(f['filename'] for f in manifest['frames'])!=FAIRVIEW_FRAMES:
        raise HTTPException(503, 'Manifeste de preuve incohérent.')
    return manifest


@router.get('/examples/fairview/evidence/{frame_index}/image')
def fairview_evidence_image(frame_index: int):
    if not 0<=frame_index<len(FAIRVIEW_FRAMES):
        raise HTTPException(404, 'Frame inconnue.')
    manifest=fairview_evidence()
    try:
        content=(FAIRVIEW_FOLDER/FAIRVIEW_FRAMES[frame_index]).read_bytes()
    except FileNotFoundError:
        raise HTTPException(404, 'Frame reçue non installée.')
    if hashlib.sha256(content).hexdigest()!=manifest['frames'][frame_index]['sha256']:
        raise HTTPException(503, 'Empreinte de la frame différente de la réception.')
    return Response(content,media_type='image/jpeg',headers={'X-Content-Type-Options':'nosniff'})


@router.post('/examples/fairview')
def import_fairview(store=Depends(get_review_store)):
    folder = ROOT/'artifacts/m5_mouhib_fairview_20261216'
    try:
        source = json.loads((folder/'m2_alert_bh-n-mobo-c_fairview.json').read_text(encoding='utf-8'))
        image = (folder/'1662418149_+00360.jpg').read_bytes()
    except FileNotFoundError:
        raise HTTPException(404, 'Exemple reçu non installé.')
    return store.add(source, image, 'image/jpeg', 'received_historical_example',
                     dict(image_size=[3072, 2048], coordinate_frame='original_image_pixels',
                          smoke_base_px=source['smoke_base_px'],
                          smoke_base_method='received unverified plume-emergence heuristic',
                          limitations='Capture 2022 / calibration 2026 non vérifiée ; crête masquant le pied du feu.',
                          field_validated=False))


@router.get('/alerts/{alert_id}')
def alert(alert_id: str, store=Depends(get_review_store)):
    try:
        return store.get(alert_id)
    except KeyError:
        raise HTTPException(404, 'Alerte inconnue.')


@router.get('/alerts/{alert_id}/image')
def image(alert_id: str, store=Depends(get_review_store)):
    try:
        content, media = store.image(alert_id)
    except KeyError:
        raise HTTPException(404, 'Image inconnue.')
    return Response(content, media_type=media, headers={'X-Content-Type-Options': 'nosniff'})


@router.post('/alerts/{alert_id}/decisions')
def decision(alert_id: str, payload: Decision, store=Depends(get_review_store)):
    try:
        return store.decide(alert_id, payload.status, payload.reviewer, payload.reason, payload.expected_revision)
    except KeyError:
        raise HTTPException(404, 'Alerte inconnue.')
    except ReviewConflict as exc:
        raise HTTPException(409, str(exc))
