"""Plot a dated forecast replay against observed next-day FIRMS detections."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score,f1_score,precision_score,recall_score
from src.data.tunisia_protocol import ROOT,CUBE
out=ROOT/'artifacts/protocol_v2';f=json.loads((ROOT/'artifacts/tunisia_forecast_latest.json').read_text(encoding='utf-8'));c=xr.open_dataset(CUBE).sel(valid_time=f['source_date']);mask=c.is_tunisia_cell.values.astype(bool)
if not bool(c.target_is_available.values):raise ValueError('Next-day observations unavailable')
y=c.next_fire_mask.values.astype(int);p=np.array(f['probability_grid']);alert=np.array(f['alert_mask']);m=y[mask];pred=alert[mask];report=dict(source_date=f['source_date'],forecast_for=f['forecast_for'],model=f['model'],threshold=f['threshold'],observed_today_cells=int(c.prev_fire_mask.values[mask].sum()),observed_tomorrow_cells=int(m.sum()),alert_cells=int(pred.sum()),true_positive_cells=int(((pred==1)&(m==1)).sum()),false_positive_cells=int(((pred==1)&(m==0)).sum()),false_negative_cells=int(((pred==0)&(m==1)).sum()),ap=float(average_precision_score(m,p[mask])) if m.any() else None,f1=float(f1_score(m,pred,zero_division=0)),precision=float(precision_score(m,pred,zero_division=0)),recall=float(recall_score(m,pred,zero_division=0)),caveat='One preselected historical replay; not a representative performance estimate or burned-perimeter validation.')
collection=json.loads((ROOT/'data/raw/tunisia/boundaries/naturalearth_admin0_countries_10m.geojson').read_text(encoding='utf-8'));geometry=next(v['geometry'] for v in collection['features'] if v['properties'].get('ADM0_A3')=='TUN' or v['properties'].get('ISO_A3')=='TUN');polygons=geometry['coordinates'] if geometry['type']=='MultiPolygon' else [geometry['coordinates']]
fig,axes=plt.subplots(1,3,figsize=(12,7),sharex=True,sharey=True)
values=[c.prev_fire_mask.values,p,y];titles=[f"Observed {f['source_date']}",f"Calibrated forecast {f['forecast_for']}",f"Observed {f['forecast_for']}"]
for i,(ax,v,title) in enumerate(zip(axes,values,titles)):
 image=ax.pcolormesh(c.longitude.values,c.latitude.values,np.ma.masked_where(~mask,v),shading='nearest',cmap='YlOrRd',vmin=0,vmax=max(.1,float(p[mask].max())) if i==1 else 1)
 for polygon in polygons:
  for ring in polygon:
   points=np.asarray(ring);ax.plot(points[:,0],points[:,1],color='#334942',linewidth=.6)
 ax.set(title=title,xlabel='Longitude',xlim=(7.4,11.9),ylim=(30.1,37.7));ax.set_aspect(1/np.cos(np.radians(34)))
 if i==1:fig.colorbar(image,ax=ax,shrink=.65,label='Detection probability')
axes[0].set_ylabel('Latitude');fig.suptitle('Tunisia historical replay · 0.25-degree presumed vegetation-fire grid');fig.tight_layout();fig.savefig(out/'case_study.png',dpi=150);plt.close(fig)
(out/'case_study.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
