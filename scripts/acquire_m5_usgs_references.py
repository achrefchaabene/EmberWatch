"""Bounded acquisition from official GNIS and USGS Topo services."""
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/m5_usgs_review'
BASE='https://carto.nationalmap.gov/arcgis/rest/services/geonames/MapServer/5/query'

def fetch(url,path):
    if path.exists():return path.read_bytes()
    with urllib.request.urlopen(url,timeout=60) as response:
        content=response.read(12_000_001)
    if len(content)>12_000_000:raise ValueError('Response exceeds bounded acquisition')
    path.write_bytes(content);return content

def main():
    OUT.mkdir(exist_ok=True)
    params={'where':"state_alpha='CA' AND gaz_name IN ('Gordon Point','Morgan Hill','San Jacinto Peak','Boucher Hill','Doane Valley','Palomar Mountain')",
            'geometry':'-117.05,33.25,-116.55,33.95','geometryType':'esriGeometryEnvelope',
            'inSR':4326,'outSR':4269,'spatialRel':'esriSpatialRelIntersects',
            'outFields':'*','returnGeometry':'true','f':'json'}
    url=BASE+'?'+urllib.parse.urlencode(params)
    data=json.loads(fetch(url,OUT/'gnis_query.json'))
    assert 'error' not in data and not data.get('exceededTransferLimit')
    assert data['spatialReference']['wkid']==4269
    for feature in data['features']:print(feature['attributes'],feature['geometry'])
    requests={'gnis_query.json':url}
    service='https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/export'
    for name,bbox,size in [('topo_local.jpg','-116.98,33.31,-116.85,33.40','900,750'),
                           ('topo_regional.jpg','-117.02,33.25,-116.52,33.9','650,850')]:
        args={'bbox':bbox,'bboxSR':4326,'imageSR':3857,'size':size,'format':'jpg','f':'json','transparent':'false'}
        u=service+'?'+urllib.parse.urlencode(args)
        metadata=json.loads(fetch(u,OUT/(name+'.json')))
        assert 'href' in metadata and 'extent' in metadata
        fetch(metadata['href'],OUT/name);requests[name]=metadata['href']
        requests[name+'.json']=u
        print('Saved',name,flush=True)
    manifest={'retrieved_date':'2026-12-15','sources':requests,
              'gnis_coordinate_crs':'EPSG:4269 NAD83',
              'camera_coordinate_crs_assumed':'EPSG:4326; HPWREN datum not independently verified',
              'basemap_attribution':'USGS The National Map, USGSTopo service; reference map only',
              'accepted_image_correspondence_count':0,
              'sha256':{n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in requests}}
    (OUT/'source_manifest.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
