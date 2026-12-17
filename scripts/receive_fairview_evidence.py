"""Preserve received frames and replay existing scores; no detector inference."""
import argparse
import csv
import hashlib
import json
import shutil
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir',type=Path,required=True)
    args=parser.parse_args()
    folder=ROOT/'artifacts/m5_mouhib_fairview_20261216'
    alert_path=folder/'m2_alert_bh-n-mobo-c_fairview.json'
    original_hash=hashlib.sha256(alert_path.read_bytes()).hexdigest()
    source=json.loads(alert_path.read_text(encoding='utf-8'))
    for name in source['evidence_frames'][:2]:
        incoming=args.source_dir/name
        data=incoming.read_bytes()
        with Image.open(incoming) as image:
            image.verify()
        with Image.open(incoming) as image:
            assert image.size==(3072,2048),name
        target=folder/name
        if target.exists() and target.read_bytes()!=data:
            raise ValueError('Existing evidence differs: '+name)
        if not target.exists():shutil.copy2(incoming,target)
    import sys
    sys.path.insert(0,str(ROOT))
    from src.detection.alert_rule import AlertRule
    score_path=folder/'fairview_bh-n_scores.csv'
    scores=list(csv.DictReader(score_path.open(encoding='utf-8-sig',newline='')))
    rule=AlertRule();by_name={};mismatches=[];window=deque(maxlen=3)
    for row in scores:
        stamp=datetime.fromtimestamp(int(row['file'].split('_')[0]),timezone.utc).isoformat().replace('+00:00','Z')
        decision=rule.update(source['camera_id'],float(row['score']),stamp)
        window.append(float(row['score'])>=.38)
        if (sum(window)>=2)!=(row['alert']=='True'):mismatches.append(row['file'])
        by_name[row['file']]=(row,stamp,decision)
    frames=[]
    for i,name in enumerate(source['evidence_frames']):
        row,stamp,decision=by_name[name]
        path=folder/name
        with Image.open(path) as image:width,height=image.size
        frames.append(dict(index=i,filename=name,image_timestamp_utc=stamp,
            offset_s=int(row['offset_s']),width=width,height=height,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            score_from_received_csv=float(row['score']),box_from_received_csv=json.loads(row['box']),
            threshold_hit=float(row['score'])>=.38,
            rolling_trigger_from_received_csv=row['alert']=='True',
            new_alert_replayed_from_scores=decision.new_alert,
            image_url=f'/api/v1/review/examples/fairview/evidence/{i}/image'))
    assert not mismatches,mismatches
    assert [f['threshold_hit'] for f in frames]==[False,True,True]
    assert [f['new_alert_replayed_from_scores'] for f in frames]==[False,False,True]
    assert frames[-1]['image_timestamp_utc']==source['t_first_detection']
    assert hashlib.sha256(alert_path.read_bytes()).hexdigest()==original_hash
    manifest=dict(received_date='2026-12-17',camera_id=source['camera_id'],sequence_id=source['sequence_id'],
        evidence_frames_complete=True,frames=frames,
        source_alert_sha256=original_hash,source_scores_sha256=hashlib.sha256(score_path.read_bytes()).hexdigest(),
        source_alert_status_unchanged=source['status'],source_alert_bytes_unchanged=True,
        verification_scope='Received file hashes/dimensions/names and replay of received CSV scores; not new image inference.',
        sender_provenance='Mouhib states these two JPEGs are unretouched validation-sequence originals; independently checked here only against received bytes/metadata.',
        score_replay=dict(rows=len(scores),mismatches_with_received_rolling_trigger_column=mismatches,k=2,n=3,threshold=.38,
            csv_alert_semantics='rolling k-of-n trigger, not new-alert episode event',
            first_alert_agrees_with_retained_hysteresis_rule=True),
        actual_detector_inference_performed=False,aggregate_m2_m3_evaluation=False,
        full_source_sequence_images_available=False,m5_mode='bearing_only',field_validated=False,
        landmark_annotations_status='pending_independent_review; AI-assisted corroboration unchanged')
    out=folder/'evidence_receipt_20261217.json'
    out.write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(evidence_frames=3,score_rows_replayed=len(scores),mismatches=len(mismatches),source_alert_unchanged=True)))

if __name__=='__main__':main()
