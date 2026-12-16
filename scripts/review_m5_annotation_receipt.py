"""Audit AI-assisted annotation corroboration without promoting it to field truth."""
import csv,hashlib,json,math,subprocess,sys,zipfile
from pathlib import Path
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/m5_annotation_receipt_20261216'

def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    archive=Path('C:/Users/moham/Downloads/M5_annotation_retour_Achref.zip')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        members=[v for v in z.infolist() if not v.is_dir()]
        assert len(members)==10
        for member in members:
            assert len(Path(member.filename).parts)==2 and member.filename.startswith('m5-annotation/')
            dest=OUT/Path(member.filename).name
            assert dest.read_bytes()==z.read(member)
    initial=OUT/'M5_Mouhib_annotations_initiales.csv';annotations=rows(initial)
    sheet=rows(OUT/'fiche_revue_M5_Claude_pour_Mouhib.csv');sheet_by_id={r['gnis_id']:r for r in sheet}
    image=json.loads((ROOT/'artifacts/hpwren/image_manifest.json').read_text())
    profile=json.loads((ROOT/'artifacts/hpwren/boucher_hill_north_profile.json').read_text())
    assert len(annotations)==2 and len(sheet)==3
    expected={'GNIS-248862':(2206,977,10),'GNIS-271368':(1500,1003,20)}
    audit=[]
    for row in annotations:
        rid=row['reference_id'];x,y,u=expected[rid];review=sheet_by_id[rid.split('-')[1]]
        assert [float(row['pixel_x']),float(row['pixel_y'])]==[x,y]
        assert 0<=x<image['width'] and 0<=y<image['height']
        assert row['camera_id']==image['camera_id'] and row['image_timestamp_utc']==image['capture_timestamp_utc_from_archive_filename']
        assert row['review_status']=='pending_independent_review'
        assert float(review['pixel_uncertainty_px'])==u
        assert review['saw_assistant_proposal_before_annotation']=='non' and review['used_model_projection_to_choose_pixel']=='non'
        audit.append(dict(reference_id=rid,pixel=[x,y],reported_pixel_uncertainty_px=u,
           uncertainty_source='review sheet, not filled in original annotation CSV',
           reported_identity_confirmation=review['identity_confirmed'],
           annotation_author=review['independent_reviewer'],
           used_for_pose_fitting_csv=row['used_for_pose_fitting'],used_for_pose_fitting_sheet=review['used_for_pose_fitting'],
           review_status=row['review_status'],missing_formal_fields=[key for key in [
            'pixel_uncertainty_px','reference_coordinate_uncertainty_m','reference_bearing_uncertainty_degrees','calibration_applicability_source'] if not row.get(key,'').strip()],
           bearing_frame=row['bearing_frame'],coordinate_crs=row['coordinate_crs']))
    morgan=sheet_by_id['1661061'];assert not morgan['pixel_x'] and not morgan['pixel_y']
    assert not any(r['reference_id']=='GNIS-1661061' for r in annotations)
    photo=ROOT/image['image_path'];assert sha(photo)==image['sha256']
    inventory=[]
    for member in members:
        path=OUT/Path(member.filename).name
        item=dict(path=path.name,source_member=member.filename,bytes=path.stat().st_size,sha256=sha(path))
        if path.suffix.lower() in ['.jpg','.png']:
            with Image.open(path) as im:item['dimensions']=list(im.size);im.verify()
        inventory.append(item)
    # Run the actual formal CLI against the unchanged pending CSV. A refusal
    # before writing any metric is expected and must stay visible as a refusal.
    target=OUT/'FORMAL_METRICS_MUST_NOT_EXIST.json'
    if target.exists():raise ValueError('Refusing to overwrite an existing formal metric artifact')
    command=[sys.executable,str(ROOT/'scripts/evaluate_hpwren_bearings.py'),'--references',str(initial),'--output',str(target)]
    proc=subprocess.run(command,capture_output=True,text=True,cwd=ROOT)
    assert proc.returncode!=0 and not target.exists() and 'not reviewed_independent' in proc.stderr
    (OUT/'formal_gate_check.log').write_text(proc.stderr,encoding='utf-8')
    # Audit metadata only: compare two input viewpoints, not ground-truth accuracy.
    pf_lat,pf_lon=33.335,-116.919
    n=math.radians(pf_lat-profile['latitude'])*6371008.8
    e=math.radians(pf_lon-profile['longitude'])*6371008.8*math.cos(math.radians(profile['latitude']))
    report=dict(date='2026-12-16',source_archive_sha256=sha(archive),crc_valid=True,source_file_count=10,
       original_annotation_csv_sha256=sha(initial),original_csv_preserved=True,
       original_camera_image_sha256=sha(photo),capture_timestamp_utc=image['capture_timestamp_utc_from_archive_filename'],
       proposed_angular_annotations=len(audit),references=audit,morgan_pixel_supplied=False,
       san_jacinto_proposal_pixel_distance_px=math.hypot(2206-2202,977-974),
       annotation_method='AI-assisted visual corroboration using reported PeakFinder panoramas; not independent human review',
       chronology_no_model_projection_and_folder02_after_freeze='declared by contributor, not independently attested by software',
       peakfinder_viewpoint=dict(latitude=pf_lat,longitude=pf_lon,height_m=1651,
          source='visible screenshot URL and contributor review sheet; rounded viewpoint, not a surveyed camera pose',
          approximate_horizontal_offset_from_current_profile_m=math.hypot(n,e)),
       formal_scoring_gate=dict(rejected=True,returncode=proc.returncode,metric_file_created=False),
       accepted_independent_angular_references=0,accepted_independent_ground_references=0,
       field_validated=False,criterion_2_degrees_established=False,
       calibration_changed=False,model_weights_changed=False,
       limitations=['Crop/annotation renderings are not the original 3072x2048 coordinate frame',
          'Use original CSV pixels, never coordinates measured in enlarged review JPEGs',
          'Reported pixel ranges are not measured probabilistic confidence intervals',
          'Official GNIS source coordinates remain NAD83; bearing uncertainty/frame and camera applicability not verified',
          'AI corroboration and agreement with an earlier proposal do not establish independent correctness',
          'PeakFinder is a modeled panorama, not surveyed ignition/ground truth',
          'This 2026 landmark receipt does not verify the 2022 Fairview camera pose',
          'No diagnostic angular residuals or field score calculated from these drafts'])
    (OUT/'receipt_manifest.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['references','limitations']},ensure_ascii=False))

if __name__=='__main__':main()
