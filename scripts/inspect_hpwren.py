"""Fetch public HPWREN metadata, with small bounded requests and local caching."""
from pathlib import Path
import requests,json,re,hashlib
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'artifacts/hpwren';out.mkdir(parents=True,exist_ok=True)
for name in ['sites.js','calibration.js','util.js']:
 path=out/name
 if not path.exists():
  response=requests.get('https://www.hpwren.ucsd.edu/cameras/'+name,timeout=30);response.raise_for_status();path.write_text(response.text,encoding='utf-8')
 print(name,path.stat().st_size)

# Decode only JSON assignments; never execute third-party JavaScript.
objects={}
for name in ['sites','calibration']:
 text=(out/(name+'.js')).read_text(encoding='utf-8')
 match=re.search(r'=\s*([\{\[])',text)
 obj,_=json.JSONDecoder().raw_decode(text[match.start(1):]);objects[name]=obj
 (out/(name+'.json')).write_text(json.dumps(obj,indent=2),encoding='utf-8')
site=objects['sites']['bh'];camera_id='bh-n-mobo-c';camera=site['cams'][camera_id];cal=objects['calibration']['bh']['cams'][camera_id]
profile=dict(camera_id=camera_id,site_name=site['name'],latitude=site['lat'],longitude=site['long'],site_elevation_raw=site['elev'],camera_agl_raw=camera['agl'],nominal_azimuth_degrees=camera['azimuth'],nominal_horizontal_fov_degrees=camera['horizontalView'],published_calibration=cal,metadata_retrieved_at_utc=datetime.fromtimestamp((out/'sites.js').stat().st_mtime,timezone.utc).isoformat(),sources=['https://www.hpwren.ucsd.edu/cameras/sites.js','https://www.hpwren.ucsd.edu/cameras/calibration.js','https://www.hpwren.ucsd.edu/cameras/help.html'],sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ['sites.js','calibration.js','util.js']},ready_for_existing_pinhole_cli=False,field_validated=False,pending=['Confirm image dimensions and exact lens mapping/coordinate conventions in HPWREN renderer','Verify units and vertical datum of site elevation and AGL before creating camera elevation','Obtain a timestamped image and establish calibration applicability to that capture date','Select known landmarks and separate pose-fitting references from held-out bearing references','Acquire compatible local DEM and validate terrain intersections before smoke-location claims'])
(out/'boucher_hill_north_profile.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')
print('Selected:',camera_id,'calibration date:',cal['calibration_date'])

page=out/'camera_interface.html'
if not page.exists():
 response=requests.get('https://www.hpwren.ucsd.edu/cameras/',timeout=30);response.raise_for_status();page.write_text(response.text,encoding='utf-8')
text=page.read_text(encoding='utf-8')
# One bounded historical block on the published calibration date, noon Pacific.
date='20261005';camera_id='bh-n-mobo-c';quarter=5
listing=out/'20261005_bh-n-mobo-c_Q5.txt'
url=f'https://cdn.hpwren.ucsd.edu/hpwren-cameras/{camera_id}/2026/{date}/{date}_{camera_id}_Q{quarter}.txt'
if not listing.exists():
 response=requests.get(url,timeout=30);response.raise_for_status();listing.write_text(response.text,encoding='utf-8')
print('Image list sample:',listing.read_text(encoding='utf-8').splitlines()[:3])

from PIL import Image
names=[line.strip() for line in listing.read_text(encoding='utf-8').splitlines() if re.fullmatch(r'\d{10}\.jpg',line.strip())]
if not names:raise ValueError('No timestamped JPEG images in archive block')
filename=names[len(names)//2];capture=datetime.fromtimestamp(int(filename[:10]),timezone.utc).isoformat()
image_url=f'https://cdn.hpwren.ucsd.edu/MTA/{camera_id}/large/{date}/Q{quarter}/{filename}'
image_path=out/'boucher_hill_north.jpg'
if not image_path.exists():
 response=requests.get(image_url,timeout=30);response.raise_for_status()
 if len(response.content)>12_000_000:raise ValueError('Image exceeds bounded sample limit')
 image_path.write_bytes(response.content)
with Image.open(image_path) as image:
 width,height=image.size;image.verify()
manifest=dict(camera_id=camera_id,url=image_url,capture_timestamp_utc_from_archive_filename=capture,archive_block_date=date,archive_quarter=quarter,width=width,height=height,sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),image_path='artifacts/hpwren/boucher_hill_north.jpg',calibration_date=cal['calibration_date'],calibration_historical_applicability_verified=False,field_validated=False)
(out/'image_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Image acquired:',width,height,capture)

# Preserve explicit native-adapter readiness without claiming field validation.
profile['native_fisheye_adapter_implemented']=(ROOT/'src/geospatial/hpwren.py').exists()
profile['projection_source_sha256']=hashlib.sha256(page.read_bytes()).hexdigest()
if profile['native_fisheye_adapter_implemented']:
 profile['pending']=['Confirm calibration historical applicability','Verify elevation/AGL units and vertical datum','Acquire independent landmark reference bearings','Acquire compatible local DEM and evaluate terrain intersections']
(out/'boucher_hill_north_profile.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')

profile["local_dem_acquired"]=(ROOT/"data/raw/hpwren/terrain/N33W117.hgt.gz").exists()
profile["native_ground_intersection_implemented"]=(ROOT/"src/geospatial/hpwren_terrain.py").exists()
if profile["local_dem_acquired"] and profile["native_ground_intersection_implemented"]:
 profile["pending"]=["Confirm independent landmark correspondences", "Verify mounting height and calibration applicability", "Evaluate held-out ground targets before field accuracy claims"]
(out/"boucher_hill_north_profile.json").write_text(json.dumps(profile,indent=2),encoding="utf-8")
