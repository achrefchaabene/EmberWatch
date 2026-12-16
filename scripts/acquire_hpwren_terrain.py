"""Acquire two local Skadi terrain tiles and HPWREN landmark catalog snapshots."""
from pathlib import Path
import requests,json,hashlib
root=Path(__file__).resolve().parents[1];folder=root/'data/raw/hpwren/terrain';folder.mkdir(parents=True,exist_ok=True);manifest=[]
items=[(f'https://s3.amazonaws.com/elevation-tiles-prod/skadi/N33/{name}.hgt.gz',folder/(name+'.hgt.gz')) for name in ['N33W117','N33W118']]
items += [('https://www.hpwren.ucsd.edu/cameras/landmarks.js',root/'artifacts/hpwren/landmarks_source.js')]
for url,path in items:
 if not path.exists():
  response=requests.get(url,timeout=60)
  if response.status_code==404:
   print('Optional source unavailable:',url,flush=True);continue
  response.raise_for_status()
  if len(response.content)>25_000_000:raise ValueError('Bounded sample download exceeded')
  path.write_bytes(response.content)
 manifest.append(dict(url=url,path=str(path.relative_to(root)),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()));print(path.name,path.stat().st_size,flush=True)
(root/'artifacts/hpwren/terrain_sources.json').write_text(json.dumps(dict(horizontal_crs='EPSG:4326',vertical_datum='EGM96',units='metres',product='Mapzen/Tilezen Skadi blended terrain, not necessarily pure SRTM',format_source='https://github.com/tilezen/joerd/blob/master/docs/formats.md',files=manifest),indent=2),encoding='utf-8')
