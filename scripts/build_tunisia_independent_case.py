"""Document a retrospective Tunisia replay alongside independent UNOSAT evidence."""
import json,hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from src.data.tunisia_protocol import CUBE

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/tunisia_case_2023'
URL='https://unosat.org/static/unosat_filesystem/3647/UNOSAT_A3_Natural_Portrait_FR20230725TUN_GouvernoratJendouba_27072023.pdf'

def main():
    forecast=json.loads((OUT/'tunisia_forecast_latest.json').read_text())
    if forecast['source_date']!='2023-07-26' or forecast['forecast_for']!='2023-07-27':raise ValueError('Unexpected replay dates')
    pdf=OUT/'UNOSAT_3647_20230727.pdf'
    if not pdf.is_file():raise FileNotFoundError('Download the original UNOSAT evidence before building the report')
    c=xr.open_dataset(CUBE)
    day=c.sel(valid_time='2023-07-26');target=c.sel(valid_time='2023-07-27')
    region=(c.latitude>=36.25)&(c.latitude<=37.25)
    lon_region=(c.longitude>=8.25)&(c.longitude<=9.5)
    mask=(region.values[:,None]&lon_region.values[None,:]&c.is_tunisia_cell.values.astype(bool))
    prob=np.asarray(forecast['probability_grid']);truth=target.prev_fire_mask.values
    active=pd.read_csv(ROOT/'data/processed/tunisia/firms_viirs_tunisia.csv')
    active=active[(active.acq_date>='2023-07-24')&(active.acq_date<='2023-07-27')&active.latitude.between(36.25,37.25)&active.longitude.between(8.25,9.5)]
    records=[]
    for r,col in zip(*np.where(mask)):
        records.append(dict(latitude=float(c.latitude[r]),longitude=float(c.longitude[col]),probability=float(prob[r,col]),
            alert=bool(prob[r,col]>=forecast['threshold']),firms_active_fire_target=bool(truth[r,col])))
    report=dict(status='retrospective_qualitative_case_documented',model=forecast['model'],source_date='2023-07-26',target_date='2023-07-27',
        evaluation_role='2023 H2 threshold/model selection period; NOT a blind test or operational reconstruction',
        region='Northwest Tunisia broad Tabarka/El Krib context box, not a verified single ignition perimeter',
        context_bbox=[8.25,36.25,9.5,37.25],grid_degrees=.25,cells=records,
        firms_detection_count_24_to_27_july=int(len(active)),
        daily_context_detections={d:int((active.acq_date==d).sum()) for d in ['2023-07-24','2023-07-25','2023-07-26','2023-07-27']},
        independent_source=dict(organisation='UNITAR UNOSAT',product_id=3647,url=URL,
            sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),satellite='Sentinel-2',observation_utc='2023-07-27T10:20:00Z',
            publication_date='2023-07-28',analysis_area_km2_approx=2800,potentially_burned_area_km2_approx=29,
            comparison_insets='Pleiades 24 June and 26 July 2023; not a Sentinel-2 before/after pair',
            field_validated=False),
        limitations=['Daily FIRMS activity and accumulated burned area are different targets',
            'Coarse .25-degree pixels cannot resolve the independent 10-m Sentinel-2 perimeter',
            'No rasterized UNOSAT perimeter or pixelwise burned-area score computed',
            'No independent ignition point assigned to any FIRMS detection',
            'UNOSAT analysis is preliminary and not field validated',
            'Raw matched Sentinel-2 before/after products and cloud review are not supplied',
            '2023 H2 participates in threshold/model selection; do not claim prospective out-of-sample accuracy',
            'Type-field product provenance caveat from the FIRMS audit still applies'])
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'case_evidence.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    active.to_csv(OUT/'firms_context_20230724_27.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(14,5),sharex=True,sharey=True)
    arrays=[day.prev_fire_mask.values,prob,truth]
    labels=['Observed FIRMS activity 26 July','Frozen model replay for 27 July','Observed FIRMS activity 27 July']
    for ax,array,title in zip(axes,arrays,labels):
        image=ax.pcolormesh(c.longitude,c.latitude,np.where(c.is_tunisia_cell,array,np.nan),vmin=0,vmax=1,cmap='YlOrRd',shading='nearest')
        ax.set(xlim=(8.25,9.5),ylim=(36.25,37.25),title=title,xlabel='Longitude')
        for lat in c.latitude.values:
            for lon in c.longitude.values:
                if 8.25<=lon<=9.5 and 36.25<=lat<=37.25:ax.add_patch(Rectangle((lon-.125,lat-.125),.25,.25,fill=False,lw=.4,edgecolor='gray'))
        ax.set_aspect(1/np.cos(np.radians(36.8)))
    axes[0].set_ylabel('Latitude');fig.colorbar(image,ax=axes,shrink=.65,label='Binary activity / predicted probability')
    fig.suptitle('Northwest Tunisia qualitative replay | selection-period data, not a blind test')
    fig.savefig(OUT/'replay_context.png',dpi=150,bbox_inches='tight');plt.close(fig)
    print(json.dumps(dict(context_detections=len(active),regional_cells=len(records),regional_alerts=sum(r['alert'] for r in records),target_positive_cells=sum(r['firms_active_fire_target'] for r in records))))

if __name__=='__main__':main()
