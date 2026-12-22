"""Evaluate camera pixel bearings against supplied real reference bearings.

CSV columns: pixel_x,pixel_y,reference_bearing_degrees. Each row must be
an independently measured real correspondence, not a generated prediction.
"""
import argparse,csv,json,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.geospatial.geolocation import ray_from_pixel,bearing_error

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--camera',type=Path,required=True);p.add_argument('--references',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();camera=json.loads(a.camera.read_text(encoding='utf-8'))
 if camera.get('pixels_undistorted') is not True:raise ValueError('Use undistorted reference pixels')
 rows=[]
 with a.references.open(encoding='utf-8-sig',newline='') as source:
  for row in csv.DictReader(source):
   pixel=[float(row['pixel_x']),float(row['pixel_y'])];reference=float(row['reference_bearing_degrees'])
   if not (0<=pixel[0]<camera['image_width'] and 0<=pixel[1]<camera['image_height']):raise ValueError('Reference pixel outside image')
   if not np.isfinite(reference):raise ValueError('Invalid reference bearing')
   ray=ray_from_pixel(pixel,camera['intrinsic'],camera['camera_to_enu'])
   if np.hypot(ray[0],ray[1])<1e-9:raise ValueError('Vertical ray has no bearing')
   predicted=math.degrees(math.atan2(ray[0],ray[1]))%360;rows.append(dict(pixel=pixel,reference=reference,predicted=predicted,error_degrees=bearing_error(predicted,reference)))
 if not rows:raise ValueError('No reference rows')
 errors=np.array([r['error_degrees'] for r in rows]);report=dict(camera_id=camera['camera_id'],n=len(rows),mean_error_degrees=float(errors.mean()),median_error_degrees=float(np.median(errors)),p95_error_degrees=float(np.quantile(errors,.95)),max_error_degrees=float(errors.max()),fraction_within_2_degrees=float((errors<=2).mean()),all_references_within_2_degrees=bool((errors<=2).all()),reference_file=str(a.references),rows=rows,caveat='Accuracy is valid only for the supplied correspondence set; evaluate calibration and test references separately.')
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
if __name__=='__main__':main()
