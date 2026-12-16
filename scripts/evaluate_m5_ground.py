"""Measure location errors only against supplied independent ground references."""
import argparse,csv,json,math,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.geospatial.hpwren_terrain import ground_intersection
from src.geospatial.reference_validation import validate_reference_rows

def distance_m(lat,lon,truth_lat,truth_lon):
    a,b=np.radians([lat,truth_lat]);dlat=b-a;dlon=math.radians(truth_lon-lon)
    return float(2*6371008.8*math.asin(min(1,math.sqrt(math.sin(dlat/2)**2+math.cos(a)*math.cos(b)*math.sin(dlon/2)**2))))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=Path(__file__).resolve().parents[1];folder=root/'artifacts/hpwren'
    profile=json.loads((folder/'boucher_hill_north_profile.json').read_text());image=json.loads((folder/'image_manifest.json').read_text())
    rows=[];errors=[]
    with args.references.open(encoding='utf-8-sig',newline='') as handle:
        for row in validate_reference_rows(list(csv.DictReader(handle)),image,'ground'):
            if not row.get('reference_source','').strip():raise ValueError('Independent reference provenance is required')
            lat,lon=float(row['reference_latitude']),float(row['reference_longitude'])
            if not np.isfinite([lat,lon]).all() or not (-90<=lat<=90 and -180<=lon<=180):raise ValueError('Invalid reference coordinates')
            hit=ground_intersection(float(row['pixel_x']),float(row['pixel_y']),profile,image)
            record=dict(reference_id=row.get('reference_id'),source=row['reference_source'],reference=row,projection=hit)
            if hit['status']=='modeled_ground_intersection':
                error=distance_m(hit['latitude'],hit['longitude'],lat,lon);errors.append(error);record['error_m']=error
            rows.append(record)
    if not rows:raise ValueError('No ground references supplied; cannot report ground accuracy')
    result=dict(n=len(rows),located=len(errors),failed=len(rows)-len(errors),
        median_error_m=float(np.median(errors)) if errors else None,p90_error_m=float(np.quantile(errors,.9)) if errors else None,
        field_validated=False,reference_uncertainty_propagated=False,
        reference_file_sha256=hashlib.sha256(args.references.read_bytes()).hexdigest(),
        reference_status='Review declarations checked; independence, camera height and calibration applicability are not certified by software',rows=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))

if __name__=='__main__':main()
