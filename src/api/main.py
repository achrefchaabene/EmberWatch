"""Minimal API that exposes the latest exported M6 forecast to the dashboard."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Body
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from src.api.detection_routes import router as detection_router
from src.api.review_routes import router as review_router


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FORECAST_PATH = PROJECT_ROOT / "artifacts" / "forecast_sample.json"
TUNISIA_FORECAST_PATH = PROJECT_ROOT / "artifacts" / "tunisia_forecast_latest.json"

app = FastAPI(title="EmberWatch Forecast API", version="1.0.0")
app.include_router(detection_router)
app.include_router(review_router)
app.add_middleware(
    CORSMiddleware,
    # The review service has no authentication: local browser clients only.
    allow_origins=[],
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def dashboard() -> str:
    """Serve a compact visual dashboard for the latest forecast."""
    return (Path(__file__).with_name("review_dashboard.html")).read_text(encoding="utf-8")


@app.get('/forecast', response_class=HTMLResponse, include_in_schema=False)
def forecast_page():
    return Path(__file__).with_name('tunisia_map.html').read_text(encoding='utf-8')


@app.get("/health")
def health() -> dict[str, str]:
    """Simple service check for the dashboard or deployment platform."""
    return {"status": "ok"}


@app.get("/api/v1/forecast/latest")
def latest_forecast() -> dict:
    """Return the newest M6 JSON forecast generated in artifacts/."""
    if not FORECAST_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No forecast found. Run scripts/export_forecast_json.py first.",
        )

    with FORECAST_PATH.open(encoding="utf-8") as forecast_file:
        return json.load(forecast_file)


@app.get("/api/v1/forecast/tunisia/latest")
def latest_tunisia_forecast() -> dict:
    """Return the latest geographic Tunisia forecast replay for the dashboard."""
    if not TUNISIA_FORECAST_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No Tunisia forecast found. Run scripts/export_protocol_forecast.py after training protocol v2.",
        )

    with TUNISIA_FORECAST_PATH.open(encoding="utf-8") as forecast_file:
        return json.load(forecast_file)


@app.get('/api/v1/forecast/tunisia/alerts')
def tunisia_alerts() -> dict:
    path = PROJECT_ROOT / 'artifacts/tunisia_forecast_alerts.geojson'
    if not path.exists():
        raise HTTPException(404, 'Export the Tunisia forecast first')
    return json.loads(path.read_text(encoding='utf-8'))


@app.get('/api/v1/forecast/tunisia/manifest')
def tunisia_delivery_manifest() -> dict:
    path = PROJECT_ROOT / 'artifacts/forecast_delivery/manifest.json'
    if not path.exists():
        raise HTTPException(404, 'Run scripts/export_forecast_delivery.py first')
    return json.loads(path.read_text(encoding='utf-8'))


@app.get('/api/v1/forecast/tunisia/raster')
def tunisia_delivery_raster() -> FileResponse:
    path = PROJECT_ROOT / 'artifacts/forecast_delivery/probability.tif'
    if not path.exists():
        raise HTTPException(404, 'Run scripts/export_forecast_delivery.py first')
    return FileResponse(path, media_type='image/tiff', filename='probability.tif')

@app.get('/api/v1/tunisia/boundary')
def tunisia_boundary() -> dict:
    path = PROJECT_ROOT / 'data/raw/tunisia/boundaries/naturalearth_admin0_countries_10m.geojson'
    if not path.exists():
        raise HTTPException(404, 'Build the Tunisia boundary mask first')
    collection = json.loads(path.read_text(encoding='utf-8'))
    for feature in collection['features']:
        properties = feature.get('properties', {})
        if properties.get('ADM0_A3') == 'TUN' or properties.get('ISO_A3') == 'TUN':
            return feature['geometry']
    raise HTTPException(404, 'Tunisia boundary missing')


@app.get('/m5-simulation', response_class=HTMLResponse, include_in_schema=False)
def m5_simulation_page() -> str:
    return Path(__file__).with_name('m5_simulation.html').read_text(encoding='utf-8')

@app.get('/api/v1/m5/simulation')
def m5_simulation_data() -> dict:
    path = PROJECT_ROOT / 'artifacts/m5_simulation/simulation.json'
    if not path.exists():
        raise HTTPException(404, 'Run scripts/simulate_m5.py first')
    return json.loads(path.read_text(encoding='utf-8'))


@app.get('/m5-hpwren', response_class=HTMLResponse, include_in_schema=False)
def hpwren_page() -> str:
    return Path(__file__).with_name('hpwren_camera.html').read_text(encoding='utf-8')

@app.get('/api/v1/m5/hpwren/image')
def hpwren_image():
    path=PROJECT_ROOT/'artifacts/hpwren/boucher_hill_north.jpg'
    if not path.exists():raise HTTPException(404,'Acquire the HPWREN sample first')
    return FileResponse(path,media_type='image/jpeg')

@app.get('/api/v1/m5/hpwren/metadata')
def hpwren_metadata():
    folder=PROJECT_ROOT/'artifacts/hpwren'
    return dict(profile=json.loads((folder/'boucher_hill_north_profile.json').read_text(encoding='utf-8')),
                image=json.loads((folder/'image_manifest.json').read_text(encoding='utf-8')),
                terrain_case=json.loads((folder/'terrain_case.json').read_text(encoding='utf-8')) if (folder/'terrain_case.json').exists() else None)

@app.get('/api/v1/m5/hpwren/ray')
def hpwren_ray(x:float,y:float,ground:bool=False):
    from src.geospatial.hpwren import pixel_to_ray,angles
    meta=hpwren_metadata();image=meta['image']
    try:ray=pixel_to_ray([x,y],image['width'],image['height'],meta['profile'])
    except ValueError as error:raise HTTPException(400,str(error))
    payload=dict(pixel_x=x,pixel_y=y,enu_ray=ray.tolist(),**angles(ray),field_validated=False,
                method='HPWREN published native fisheye projection',camera_id=image['camera_id'])
    if ground:
        from src.geospatial.hpwren_terrain import ground_intersection
        payload['ground']=ground_intersection(x,y,meta['profile'],image)
    return payload


@app.post('/api/v1/m5/geolocate')
def geolocate_detection(payload: dict = Body(...)):
    """Role A original-frame detection to conditional Role C location for Role B."""
    from src.geospatial.alert_location import geolocate_alert
    from src.geospatial.hpwren_terrain import terrain
    meta=hpwren_metadata()
    try:
        if payload.get('schema_version')=='1.0' and 't_first_detection' in payload:
            from src.geospatial.detection_handoff import normalize_m2_alert
            request=normalize_m2_alert(payload)
            result=geolocate_alert(request,meta['profile'],meta['image'],terrain())
            result.update(source_detection=payload,source_detection_preserved=True,
                          integration_contract_status='proposal_pending_role_b_review')
            return result
        return geolocate_alert(payload,meta['profile'],meta['image'],terrain())
    except (ValueError,TypeError,KeyError) as error:
        raise HTTPException(400,str(error))


@app.get('/m5-alert', response_class=HTMLResponse, include_in_schema=False)
def m5_alert_page():
    return Path(__file__).with_name('m5_alert.html').read_text(encoding='utf-8')


@app.get('/api/v1/m5/examples/fairview')
def fairview_example():
    """Fixed received example; a review sample, not a new fire alert."""
    path=PROJECT_ROOT/'artifacts/m5_mouhib_fairview_20261216/m2_alert_bh-n-mobo-c_fairview.json'
    if not path.exists():raise HTTPException(404,'Received Fairview example not installed')
    return dict(detection=json.loads(path.read_text(encoding='utf-8')),
        image_url='/api/v1/m5/examples/fairview/image',synthetic=False,
        limitation='2022 capture / 2026 calibration unverified; heuristic plume emergence, not fire ground contact; bearing-only')


@app.get('/api/v1/m5/examples/fairview/image')
def fairview_example_image():
    path=PROJECT_ROOT/'artifacts/m5_mouhib_fairview_20261216/1662418149_+00360.jpg'
    if not path.exists():raise HTTPException(404,'Received Fairview original image not installed')
    return FileResponse(path,media_type='image/jpeg')
