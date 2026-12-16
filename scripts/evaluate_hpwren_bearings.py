"""Score native HPWREN pixels against independently supplied reference bearings."""
import sys,json,csv,argparse,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.geospatial.hpwren import pixel_to_ray,angles
from src.geospatial.geolocation import bearing_error
from src.geospatial.reference_validation import validate_reference_rows

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--references',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=Path(__file__).resolve().parents[1];folder=root/'artifacts/hpwren';profile=json.loads((folder/'boucher_hill_north_profile.json').read_text(encoding='utf-8'));image=json.loads((folder/'image_manifest.json').read_text(encoding='utf-8'));rows=[]
 with a.references.open(encoding='utf-8-sig',newline='') as source:
  for row in validate_reference_rows(list(csv.DictReader(source)),image,'angular'):
   reference=float(row['reference_bearing_degrees'])
   if not np.isfinite(reference) or not 0<=reference<360:raise ValueError('Reference bearing must be in [0,360)')
   pixel=[float(row['pixel_x']),float(row['pixel_y'])];predicted=angles(pixel_to_ray(pixel,image['width'],image['height'],profile))['azimuth_degrees'];rows.append(dict(reference=row,pixel=pixel,reference_bearing_degrees=reference,predicted_bearing_degrees=predicted,error_degrees=bearing_error(predicted,reference)))
 if not rows:raise ValueError('No independently referenced landmarks supplied')
 errors=np.array([r['error_degrees'] for r in rows]);report=dict(camera_id=image['camera_id'],image_timestamp_utc=image['capture_timestamp_utc_from_archive_filename'],n=len(rows),mean_error_degrees=float(errors.mean()),p95_error_degrees=float(np.quantile(errors,.95)),max_error_degrees=float(errors.max()),fraction_within_2_degrees=float((errors<=2).mean()),reference_validation_status='User-supplied references; independence and landmark identity must be reviewed',rows=rows)
 report.update(reference_file_sha256=hashlib.sha256(a.references.read_bytes()).hexdigest(),
  median_error_degrees=float(np.median(errors)),all_nominal_errors_within_2_degrees=bool((errors<=2).all()),
  field_validated=False,reference_uncertainty_propagated=False,
  criterion_2_degrees_status='nominal_reference_set_only_not_field_certification',
  reference_validation_status='Review declarations checked; identity, independence, pose and uncertainty are not certified by software')
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
if __name__=='__main__':main()
