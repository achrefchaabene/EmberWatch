"""Plot measured reliability with bin support and model comparison."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parents[1]/'artifacts/protocol_v2';reports=json.loads((out/'evaluation.json').read_text(encoding='utf-8'))
fig,(ax,hist)=plt.subplots(2,1,figsize=(8,8),gridspec_kw={'height_ratios':[3,1]},sharex=True)
ax.plot([0,1],[0,1],'--',color='gray',label='Perfect calibration')
for name,r in reports.items():
 if 'test_calibrated' not in r:continue
 b=r['reliability_bins'];ax.plot([v['predicted'] for v in b],[v['observed'] for v in b],'o-',label=name)
 scores=np.load(out/f'{name}_test_scores.npz')['calibrated'];counts,edges=np.histogram(scores,bins=np.linspace(0,1,11));hist.stairs(counts,edges,label=name)
ax.set(title='Tunisia test reliability (2024–2025)',ylabel='Observed detection frequency',xlim=(0,1),ylim=(0,1));ax.legend();hist.set(xlabel='Calibrated probability',ylabel='Pixel-days',yscale='log');hist.grid(alpha=.2);fig.text(.5,.01,'Sparse high-probability bins are noisy; see counts in evaluation.json.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.03,1,1));fig.savefig(out/'reliability.png',dpi=150);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9,4));names=list(reports)
for ax,metric,label in zip(axes,['ap','f1'],['Average precision','F1 at validation-selected threshold']):
 values=[reports[n].get('test_calibrated',reports[n]['test_raw'])[metric] for n in names];bars=ax.bar(names,values,color=['#71827a','#b0b9b2','#dc9b3d','#318b72']);ax.set(title=label,ylim=(0,.5));ax.bar_label(bars,fmt='%.3f',padding=3);ax.tick_params(axis='x',rotation=20)
fig.suptitle('Same country mask and test dates for every model');fig.tight_layout();fig.savefig(out/'model_comparison.png',dpi=150);plt.close(fig)
print('Wrote reliability.png and model_comparison.png')
