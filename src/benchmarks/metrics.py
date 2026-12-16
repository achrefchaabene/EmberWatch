"""Bounded-memory pooled pixel metrics, quantized to fixed probability bins."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class Histogram:
    def __init__(self, bins=65536):
        self.pos = np.zeros(bins, dtype='int64')
        self.neg = np.zeros(bins, dtype='int64')

    @property
    def centers(self):
        return (np.arange(len(self.pos))+.5)/len(self.pos)

    def update(self,y,p,valid=None):
        y,p = np.asarray(y).reshape(-1),np.asarray(p).reshape(-1)
        mask = np.ones(y.size,bool) if valid is None else np.asarray(valid).reshape(-1)>0
        if not np.isfinite(p[mask]).all() or ((p[mask]<0)|(p[mask]>1)).any():
            raise ValueError('Non-finite or out-of-range predictions')
        if not np.isin(y[mask],[0,1]).all():
            raise ValueError('Non-binary labels')
        y,p = y[mask],p[mask]
        ids = np.minimum((p*len(self.pos)).astype('int64'),len(self.pos)-1)
        self.pos += np.bincount(ids[y>0],minlength=len(self.pos))
        self.neg += np.bincount(ids[y==0],minlength=len(self.pos))

    def threshold(self):
        tp = np.cumsum(self.pos[::-1])[::-1]
        fp = np.cumsum(self.neg[::-1])[::-1]
        f = 2*tp/np.maximum(tp+fp+self.pos.sum(),1)
        # Thresholds coincide with the lower edge of each probability bin.
        return float(np.argmax(f)/len(f))

    def calibrated(self,coef,intercept):
        p = np.clip(self.centers,1e-7,1-1e-7)
        q = 1/(1+np.exp(-np.clip(coef*np.log(p/(1-p))+intercept,-80,80)))
        ids = np.minimum((q*len(p)).astype('int64'),len(p)-1)
        result = Histogram(len(p))
        np.add.at(result.pos,ids,self.pos)
        np.add.at(result.neg,ids,self.neg)
        return result

    def platt(self):
        p = np.clip(self.centers,1e-7,1-1e-7)
        z = np.log(p/(1-p))
        if not self.pos.sum() or not self.neg.sum():
            raise ValueError('Calibration split must contain both classes')
        occupied=(self.pos+self.neg)>0
        z=z[occupied];pos=self.pos[occupied];count=(self.pos+self.neg)[occupied]
        total=count.sum()
        def objective(parameters):
            a,b=parameters;logits=a*z+b
            value=(count*np.logaddexp(0,logits)-pos*logits).sum()/total
            error=count*expit(logits)-pos
            return value,np.array([(error*z).sum(),error.sum()])/total
        # Nonnegative slope preserves ranking. A useless/inverted model may fit slope 0,
        # yielding the calibration prevalence, rather than failing or reversing ranks.
        fitted=minimize(objective,[1.,0.],jac=True,bounds=[(0,None),(None,None)],
                        method='L-BFGS-B',options={'maxiter':500,'ftol':1e-12})
        if not fitted.success:raise ValueError(f'Calibration failed: {fitted.message}')
        return float(fitted.x[0]),float(fitted.x[1])

    def metrics(self,threshold=.5):
        pos,neg = self.pos[::-1],self.neg[::-1]
        tp,fp = np.cumsum(pos),np.cumsum(neg)
        precision = tp/np.maximum(tp+fp,1)
        ap = float((precision*pos).sum()/max(self.pos.sum(),1)) if self.pos.sum() else None
        selected = np.arange(len(pos))/len(pos) >= threshold
        hit,false = int(self.pos[selected].sum()),int(self.neg[selected].sum())
        count = int(self.pos.sum()+self.neg.sum())
        p = self.centers
        brier = float((self.pos*(1-p)**2+self.neg*p**2).sum()/max(count,1))
        reliability = []
        for ids in np.array_split(np.arange(len(p)),15):
            n = int((self.pos[ids]+self.neg[ids]).sum())
            if n:
                reliability.append(dict(count=n,probability=float(((self.pos[ids]+self.neg[ids])*p[ids]).sum()/n),
                                        frequency=float(self.pos[ids].sum()/n)))
        ece = sum(r['count']*abs(r['probability']-r['frequency']) for r in reliability)/max(count,1)
        return dict(ap=ap,f1=2*hit/max(hit+false+int(self.pos.sum()),1),
                    precision=hit/max(hit+false,1),recall=hit/max(int(self.pos.sum()),1),
                    brier=brier,ece=ece,pixels=count,positives=int(self.pos.sum()),
                    threshold=threshold,reliability=reliability,
                    metric_method=f'pooled pixel histogram; {len(p)} bins; AP/Brier/ECE quantized')
