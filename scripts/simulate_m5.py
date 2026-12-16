"""Reproducible synthetic camera/terrain sensitivity experiment; no field claims."""
import sys,json,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.geospatial.geolocation import ray_from_pixel,intersect_terrain,bearing_error,R,position

ROOT=Path(__file__).resolve().parents[1]

def rotation(yaw_deg=0,pitch_deg=7):
    yaw,pitch=np.radians([yaw_deg,pitch_deg]);right=np.array([np.cos(yaw),-np.sin(yaw),0]);forward=np.array([np.sin(yaw)*np.cos(pitch),np.cos(yaw)*np.cos(pitch),-np.sin(pitch)])
    return np.column_stack([right,np.cross(forward,right),forward])

def run():
    rng=np.random.default_rng(42);lat,lon=36.6,8.7;height=180.;k=np.array([[900,0,640],[0,900,360],[0,0,1.]])
    rot=rotation()
    def terrain(latitude,longitude):
        east=np.radians(longitude-lon)*R*np.cos(np.radians(lat));north=np.radians(latitude-lat)*R
        return 100+.02*east+.03*north
    targets=[]
    for north in [200,400,600,800,1200]:
        for east in [-200,-100,0,100,200]:
            altitude=100+.02*east+.03*north;camera=rot.T@np.array([east,north,altitude-height]);pixel=(k@camera)[:2]/camera[2]
            if camera[2]>0 and 0<=pixel[0]<1280 and 0<=pixel[1]<720:
                targets.append(dict(id=len(targets),east=east,north=north,pixel=pixel.tolist(),reference_bearing=math.degrees(math.atan2(east,north))%360))
    specs=[dict(id='ideal',label='Ideal geometry',pixel_sigma=0,yaw_sigma=0,pitch_sigma=0,height_sigma=0,repeats=1),
        dict(id='pixel',label='Pixel noise: sigma 1 px',pixel_sigma=1,yaw_sigma=0,pitch_sigma=0,height_sigma=0,repeats=20),
        dict(id='pose',label='Pose noise: yaw 1°, pitch 0.5°',pixel_sigma=0,yaw_sigma=1,pitch_sigma=.5,height_sigma=0,repeats=20),
        dict(id='combined',label='Combined + height sigma 2 m',pixel_sigma=1,yaw_sigma=1,pitch_sigma=.5,height_sigma=2,repeats=20)]
    scenarios=[]
    for spec in specs:
        rows=[];failures=[]
        for repeat in range(spec['repeats']):
            # Pose/height error is shared across this simulated camera capture.
            estimated_rotation=rotation(rng.normal(0,spec['yaw_sigma']),7+rng.normal(0,spec['pitch_sigma']));estimated_height=height+rng.normal(0,spec['height_sigma'])
            for target in targets:
                pixel=np.array(target['pixel'])+rng.normal(0,spec['pixel_sigma'],2)
                try:
                    ray=ray_from_pixel(pixel,k,estimated_rotation);result=intersect_terrain(lat,lon,estimated_height,ray,terrain,max_range_m=3000)
                    east=np.radians(result['longitude']-lon)*R*np.cos(np.radians(lat));north=np.radians(result['latitude']-lat)*R
                    rows.append(dict(target_id=target['id'],repeat=repeat,east=float(east),north=float(north),position_error_m=float(np.hypot(east-target['east'],north-target['north'])),bearing_error_deg=bearing_error(result['bearing_degrees'],target['reference_bearing'])))
                except ValueError as error:failures.append(dict(target_id=target['id'],repeat=repeat,reason=str(error)))
        distances=np.array([r['position_error_m'] for r in rows]);angles=np.array([r['bearing_error_deg'] for r in rows]);total=len(rows)+len(failures)
        summary=dict(attempts=total,successes=len(rows),failures=len(failures),mean_position_error_m=float(distances.mean()),p95_position_error_m=float(np.quantile(distances,.95)),max_position_error_m=float(distances.max()),mean_bearing_error_deg=float(angles.mean()),p95_bearing_error_deg=float(np.quantile(angles,.95)),max_bearing_error_deg=float(angles.max()),fraction_attempts_within_2_deg=float((angles<=2).sum()/total))
        scenarios.append(dict(**spec,summary=summary,estimates=rows,failure_details=failures))
    ideal=scenarios[0]['summary'];assert ideal['failures']==0 and ideal['max_position_error_m']<1e-4 and ideal['max_bearing_error_deg']<1e-6
    payload=dict(simulation=True,field_validated=False,seed=42,coordinate_system='Local ENU metres',caveat='Synthetic planar terrain, ideal undistorted pinhole camera. Arbitrary Tunisia anchor is not a real installation. Noise is assumed Gaussian, not measured. Simulated <=2° results do not establish field accuracy.',camera=dict(latitude=lat,longitude=lon,elevation_m=height,image_width=1280,image_height=720,intrinsic=k.tolist(),camera_to_enu=rot.tolist(),pixels_undistorted=True,height_datum='synthetic local datum',dem_height_datum='synthetic local datum',camera_id='virtual-demo'),terrain=dict(base_elevation_m=100,east_slope=.02,north_slope=.03),targets=targets,scenarios=scenarios)
    out=ROOT/'artifacts/m5_simulation';out.mkdir(parents=True,exist_ok=True);(out/'simulation.json').write_text(json.dumps(payload,indent=2),encoding='utf-8');(out/'camera.json').write_text(json.dumps(payload['camera'],indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(12,5));pixels=np.array([t['pixel'] for t in targets]);axes[0].scatter(pixels[:,0],pixels[:,1],c='#d76b24');axes[0].set(xlim=(0,1280),ylim=(720,0),xlabel='Undistorted pixel x',ylabel='Undistorted pixel y',title='Virtual camera: known ground targets')
    combined=scenarios[-1]['estimates'];axes[1].scatter([r['east'] for r in combined],[r['north'] for r in combined],alpha=.18,s=10,label='Noisy estimates');axes[1].scatter([t['east'] for t in targets],[t['north'] for t in targets],marker='x',color='black',label='Known targets');axes[1].scatter([0],[0],marker='^',color='red',label='Virtual camera');axes[1].set(xlabel='East (m)',ylabel='North (m)',title='Combined synthetic noise');axes[1].legend();axes[1].set_aspect('equal',adjustable='datalim');fig.suptitle('M5 SIMULATION ONLY — not field validation');fig.tight_layout();fig.savefig(out/'simulation.png',dpi=150);plt.close(fig)
    lines=['# M5 virtual-camera simulation','','Synthetic experiment only. No real camera or measured field accuracy.','',payload['caveat'],'',f'{len(targets)} visible known targets are projected into the virtual camera before reconstruction. The terrain is an analytic sloped plane, not a measured DEM. The camera origin is 80 m above its local terrain. Pose errors are shared per repeat; pixel noise is independent per target. Seed: 42.','','| Scenario | Success / attempts | Mean position m | P95 position m | P95 bearing ° | Attempts within 2° |','|---|---:|---:|---:|---:|---:|']
    for s in scenarios:
        m=s['summary'];lines.append(f"| {s['label']} | {m['successes']}/{m['attempts']} | {m['mean_position_error_m']:.3f} | {m['p95_position_error_m']:.3f} | {m['p95_bearing_error_deg']:.3f} | {100*m['fraction_attempts_within_2_deg']:.1f}% |")
    lines+=['','![Synthetic camera experiment](../artifacts/m5_simulation/simulation.png)','','The ideal scenario checks numerical correctness against independently specified target coordinates. Noisy scenarios illustrate sensitivity under assumed perturbations; they are not calibration estimates or a real-world acceptance test. Height/pitch error can create large distance errors even when bearing error is small. Real terrain occlusion, lens distortion, smoke-base ambiguity, curvature and atmospheric refraction are not represented.','','Reproduce: `python scripts/simulate_m5.py`. Open `/m5-simulation` on the local API for the interactive scenario viewer.']
    (ROOT/'docs/M5_SIMULATION_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps({s['id']:s['summary'] for s in scenarios},indent=2))
    return payload

if __name__=='__main__':run()
