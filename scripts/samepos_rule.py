import json, sys, numpy as np, pandas as pd
def load(p):
    recs=[json.loads(l) for l in open(p)]
    df=pd.DataFrame(recs).sort_values(['sequence','offset']).reset_index(drop=True)
    return df
def iou(a,b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1]); x2,y2=min(a[2],b[2]),min(a[3],b[3])
    i=max(0,x2-x1)*max(0,y2-y1); u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i
    return i/u if u>0 else 0
def alerts(g, thr, k, n, spatial, iou_min):
    B=[[b for b in bx if b[4]>=thr] for bx in g.boxes]
    out=[]
    for t in range(len(B)):
        win=B[max(0,t-n+1):t+1]
        if not spatial:
            out.append(sum(1 for w in win if w)>=k); continue
        ok=False
        for b in B[t]:
            c=1+sum(1 for w in win[:-1] if any(iou(b,o)>=iou_min for o in w))
            if c>=k: ok=True; break
        out.append(ok)
    return np.array(out)
def evaluate(df, thr,k,n,spatial,iou_min=0.1):
    fa,det,ttd=[],[],[]
    for _,g in df.groupby('sequence',sort=False):
        al=alerts(g,thr,k,n,spatial,iou_min); sm=g.smoke.values
        fa.append(al[~sm].any()); d=al[sm].any(); det.append(d)
        ttd.append(g.offset.values[sm][al[sm].argmax()]/60 if d else np.nan)
    fa,det=np.array(fa),np.array(det); tp,fp=det.sum(),fa.sum(); p=tp/max(tp+fp,1); r=det.mean()
    return dict(thr=thr,rule=f'{k}/{n}',spatial=spatial,iou=iou_min if spatial else None,
        seq_fa=round(fa.mean(),3),fa_n=int(fp),detected=round(r,3),median_ttd=round(np.nanmedian(ttd),1),
        mean_ttd=round(np.nanmean(ttd),1),f1=round(2*p*r/max(p+r,1e-9),3))
name,path=sys.argv[1],sys.argv[2]
df=load(path); rows=[]
for thr in (0.20,0.25,0.30,0.34,0.38):
    for k,n in ((2,3),(3,5),(2,2),(3,3)):
        rows.append(evaluate(df,thr,k,n,False))
        for io in (0.1,0.3):
            rows.append(evaluate(df,thr,k,n,True,io))
r=pd.DataFrame(rows); r.to_csv(f'samepos_{name}_grid.csv',index=False)
print(name, df.sequence.nunique(),'seq'); print(r.to_string())
