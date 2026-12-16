"""Audit, preserve and summarize a completed Kaggle benchmark without retraining."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    a=parser.parse_args()
    output=ROOT/'artifacts/wfts_final';output.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.archive) as z:
        if z.testzip():raise ValueError('Corrupt archive')
        prefix='fold_0/seed_42/'
        status=json.loads(z.read(prefix+'status.json'))
        config=json.loads(z.read(prefix+'config.json'))
        test=json.loads(z.read(prefix+'test_results.json'))
        validations=[json.loads(z.read(n)) for n in z.namelist() if n.endswith('/validation.json')]
        assert status['status']=='completed' and status['fold_id']==0 and status['seed']==42
        assert len(validations)==10 and len({v['name'] for v in validations})==10
        selected=max((v for v in validations if v['kind']=='convlstm'),key=lambda v:v['selection']['ap'])
        assert {r['name'] for r in test}=={'persistence_d1_none','logistic_d1_none','unet_d1_bce',selected['name']}
        assert len({(r['calibrated']['pixels'],r['calibrated']['positives']) for r in test})==1
        for r in test:
            validation=next(v for v in validations if v['name']==r['name'])
            assert r['calibrated']['threshold']==validation['calibration']['threshold']
            m=r['calibrated']
            assert abs(m['f1']-2*m['precision']*m['recall']/(m['precision']+m['recall']))<1e-12
            assert sum(bin['count'] for bin in m['reliability'])==m['pixels']
        for path in [ROOT/'scripts/run_wfts_benchmark.py',*[ROOT/'src/benchmarks'/n for n in ['wfts.py','models.py','metrics.py']]]:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==config['source_sha256'][path.name],path.name
        beats=all(next(r for r in test if r['name']==selected['name'])['calibrated'][metric]>r['calibrated'][metric]
                  for r in test if r['name'] in ['persistence_d1_none','logistic_d1_none'] for metric in ['ap','f1'])
        assert beats==status['acceptance_beats_persistence_and_lr']
        # Preserve all outputs, including checkpoints, only below this dedicated folder.
        for item in z.infolist():
            destination=(output/item.filename).resolve()
            if not destination.is_relative_to(output.resolve()):raise ValueError('Unsafe archive path')
            if (item.external_attr>>16)&0o170000==0o120000:raise ValueError('Symlink not allowed')
            if item.is_dir():destination.mkdir(parents=True,exist_ok=True)
            else:
                destination.parent.mkdir(parents=True,exist_ok=True)
                destination.write_bytes(z.read(item))
    provenance=dict(source_archive=a.archive.name,sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),
        fold_id=0,seed=42,validation_experiments=10,test_models=4,
        selected_temporal=selected['name'],observed_beats_persistence_and_lr=beats,
        metric_method='Pooled pixel histogram with 65536 probability bins; AP/Brier/ECE quantized',
        limitations=['Single fold and seed; no 12-fold replication or uncertainty estimate.',
                     'Project architecture/preprocessing differ from the published paper.',
                     'Scores describe satellite detection labels, not burned-perimeter or field accuracy.',
                     'ECE is dominated by a rare-event background; inspect reliability support.',
                     'Overall Role C acceptance and team delivery remain separate.'])
    (output/'audit.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    columns=['name','ap','f1','precision','recall','brier','ece','threshold','pixels','positives']
    with (output/'test_comparison.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader()
        for r in test:writer.writerow(dict(name=r['name'],**{k:r['calibrated'][k] for k in columns[1:]}))
    with (output/'validation_study.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=['name','days','loss','ap','f1','brier','ece']);writer.writeheader()
        for r in validations:writer.writerow(dict(name=r['name'],days=r['days'],loss=r['loss'],
            **{k:r['selection'][k] for k in ['ap','f1','brier','ece']}))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['Persistence','Pixel LR','U-Net 1 day','ConvLSTM 5 days BCE']
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,key,title in zip(axes,['ap','f1'],['Test AP (quantized)','Test F1 at validation-selected threshold']):
        values=[r['calibrated'][key] for r in test]
        ax.bar(range(4),values,color=['#9aa5b1','#748da1','#39799e','#155b50'])
        ax.set_xticks(range(4),labels,rotation=18,ha='right');ax.set_ylim(0,.7);ax.set_title(title)
        for i,value in enumerate(values):ax.text(i,value+.012,f'{value:.4f}',ha='center',fontsize=9)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('WildfireSpreadTS — fold 0, seed 42, held-out year 2021')
    fig.tight_layout();fig.savefig(output/'test_comparison.png',dpi=180);plt.close(fig)
    groups=[('Input days at BCE',[f'convlstm_d{d}_bce' for d in [1,2,3,5]],['1','2','3','5']),
            ('Loss at five days',[f'convlstm_d5_{loss}' for loss in ['bce','focal','dice','tversky']],['BCE','Focal','Dice','Tversky'])]
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,(title,names,xlabels) in zip(axes,groups):
        rows=[next(r for r in validations if r['name']==n) for n in names]
        for key,marker in [('ap','o'),('f1','s')]:ax.plot(xlabels,[r['selection'][key] for r in rows],marker=marker,label=key.upper())
        ax.set_title(title);ax.set_ylim(0,.55);ax.set_ylabel('Selection validation score');ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Controlled ablations — validation only, same targets, one fold/seed')
    fig.tight_layout();fig.savefig(output/'validation_ablations.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,5))
    ax.plot([0,1],[0,1],'--',color='gray',label='Ideal calibration')
    for r,label in zip(test[1:],labels[1:]):
        bins=r['calibrated']['reliability']
        ax.plot([b['probability'] for b in bins],[b['frequency'] for b in bins],marker='.',label=label)
    ax.set(xlabel='Mean predicted probability',ylabel='Observed positive frequency',
           title='Test reliability after validation calibration',xlim=(0,1),ylim=(0,1))
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(output/'test_reliability.png',dpi=180);plt.close(fig)
    lines=['# WildfireSpreadTS final result for the configured fold and seed','',
        'All ten validation experiments and four held-out test evaluations completed. '
        'The selected temporal model is ConvLSTM with five input days and BCE, chosen by validation AP.',
        '', '## Held-out test results','', '| Model | AP quantized | F1 | Precision | Recall | Brier | ECE |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in test:
        m=r['calibrated'];lines.append('| '+r['name']+' | '+' | '.join(f'{m[k]:.6f}' for k in ['ap','f1','precision','recall','brier','ece'])+' |')
    lines+=['','The temporal model exceeds persistence and logistic regression in both AP and F1 '
        'on this test domain. Its improvement over U-Net is smaller and has no statistical uncertainty estimate.',
        '', 'The test comprises 226,485,248 known pixel labels with 728,700 positives. '
        'Training years: 2018–2019; validation: 2020, partitioned by event; held-out test: 2021. '
        'All model thresholds are the saved validation-selected thresholds, not retuned on test.',
        '', '## Controlled validation studies','', '| Days at BCE | AP | F1 |','|---|---:|---:|']
    for day in [1,2,3,5]:
        r=next(r for r in validations if r['name']==f'convlstm_d{day}_bce');m=r['selection']
        lines.append(f'| {day} | {m["ap"]:.6f} | {m["f1"]:.6f} |')
    lines+=['','| Loss at five days | AP | F1 |','|---|---:|---:|']
    for loss in ['bce','focal','dice','tversky']:
        r=next(r for r in validations if r['name']==f'convlstm_d5_{loss}');m=r['selection']
        lines.append(f'| {loss} | {m["ap"]:.6f} | {m["f1"]:.6f} |')
    lines+=['','Dice deteriorated after its early best checkpoint; Tversky stayed at prevalence-level AP. '
        'These are negative findings under the registered configuration, not universal claims about these losses. '
        'They must remain in the report; no test-driven hyperparameter retuning was performed.',
        '', '## Calibration','',
        'The selected temporal model has raw test Brier 0.00192234 / ECE 0.00104863, '
        'and calibrated Brier 0.00191488 / ECE 0.00048969. Ranking AP is nearly unchanged. '
        'Raw F1 at threshold 0.5 and calibrated F1 at the validation-selected threshold differ in both '
        'calibration and decision threshold; their difference must not be attributed to calibration alone.',
        '', '![Test comparison](../artifacts/wfts_final/test_comparison.png)',
        '', '![Validation ablations](../artifacts/wfts_final/validation_ablations.png)',
        '', '![Test reliability](../artifacts/wfts_final/test_reliability.png)',
        '', '## Limits and remaining work','']
    lines+=['- '+x for x in provenance['limitations']]
    lines+=['','This closes the execution of the registered one-fold public benchmark, not all Role C work. '
        'Current model card, bilingual final report and Role B handoff are provided. Still required: channel/explainability requirements, '
        'documented Tunisia satellite event study, M5 independent accuracy/uncertainty evidence, '
        'and agreement/integration with Role B.',
        '', 'Evidence is preserved under artifacts/wfts_final, with archive provenance and checks in audit.json. '
        'The earlier Arabic/French teaching guide is dated November 11 and remains a historical snapshot.']
    report=ROOT/'docs/WFTS_FINAL_RESULTS.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='audited',selected=selected['name'],beats_baselines=beats,
                         report=str(report),artifacts=str(output))))


if __name__=='__main__':main()
