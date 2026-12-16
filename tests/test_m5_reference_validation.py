"""Synthetic software fixtures only; these tests provide no field references."""
import contextlib
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.geospatial.reference_validation import validate_reference_rows

ROOT=Path(__file__).resolve().parents[1]
IMAGE=json.loads((ROOT/'artifacts/hpwren/image_manifest.json').read_text())

def fixture(kind='angular',**changes):
    row=dict(reference_id='SYNTHETIC-SOFTWARE-TEST',reference_source='Synthetic unit-test fixture, not a geographic reference',
        independent_reviewer='TEST FIXTURE',calibration_applicability_source='TEST FIXTURE',
        camera_id=IMAGE['camera_id'],image_timestamp_utc=IMAGE['capture_timestamp_utc_from_archive_filename'],
        pixel_x='1536',pixel_y='1300',pixel_uncertainty_px='2',review_status='reviewed_independent',
        used_for_pose_fitting='false')
    if kind=='angular':row.update(reference_bearing_degrees='0',reference_bearing_uncertainty_degrees='.1',
                                 bearing_frame='true_north',reference_method='Synthetic angular fixture')
    else:row.update(reference_latitude='33.35',reference_longitude='-116.92',coordinate_crs='EPSG:4326',
                    ground_contact_confirmed='true',reference_uncertainty_m='5',camera_height_source='TEST FIXTURE')
    row.update(changes);return row

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

class ReviewGateTests(unittest.TestCase):
    def test_pending_real_assistant_annotation_rejected(self):
        with (ROOT/'artifacts/m5_usgs_review/assistant_visual_annotation_DRAFT.csv').open(encoding='utf-8-sig',newline='') as h:
            rows=list(csv.DictReader(h))
        with self.assertRaisesRegex(ValueError,'reviewed_independent'):validate_reference_rows(rows,IMAGE,'angular')

    def test_calibration_and_unknown_membership_rejected(self):
        for value in ['true','unknown','']:
            with self.subTest(value=value),self.assertRaises(ValueError):
                validate_reference_rows([fixture(used_for_pose_fitting=value)],IMAGE,'angular')

    def test_required_provenance_and_uncertainty_not_optional(self):
        for key in ['reference_id','reference_source','independent_reviewer','calibration_applicability_source',
                    'pixel_uncertainty_px','reference_bearing_uncertainty_degrees','reference_method']:
            with self.subTest(key=key),self.assertRaises(ValueError):validate_reference_rows([fixture(**{key:''})],IMAGE,'angular')

    def test_camera_timestamp_frame_and_pixel_must_match(self):
        for changes in [dict(camera_id='another'),dict(image_timestamp_utc='2026-10-05T20:31:04Z'),
                        dict(image_timestamp_utc='2026-10-05T20:30:04'),dict(bearing_frame='magnetic'),
                        dict(pixel_x='3072'),dict(pixel_y='nan')]:
            with self.subTest(changes=changes),self.assertRaises(ValueError):validate_reference_rows([fixture(**changes)],IMAGE,'angular')

    def test_equivalent_utc_timestamp_and_zero_bearing_accepted(self):
        rows=validate_reference_rows([fixture(image_timestamp_utc='2026-10-05T20:30:04Z')],IMAGE,'angular')
        self.assertEqual(rows[0]['reference_bearing_degrees'],0)

    def test_duplicates_do_not_inflate_reference_count(self):
        for second in [fixture(pixel_x='1600'),fixture(reference_id='different')]:
            with self.assertRaisesRegex(ValueError,'Duplicate'):validate_reference_rows([fixture(),second],IMAGE,'angular')

    def test_invalid_numeric_uncertainties_and_angles_rejected(self):
        for changes in [dict(reference_bearing_degrees='360'),dict(reference_bearing_uncertainty_degrees='nan'),
                        dict(pixel_uncertainty_px='-1'),dict(reference_bearing_uncertainty_degrees='inf')]:
            with self.subTest(changes=changes),self.assertRaises(ValueError):validate_reference_rows([fixture(**changes)],IMAGE,'angular')

    def test_ground_datums_contact_and_height_are_required(self):
        for changes in [dict(coordinate_crs='EPSG:4269'),dict(ground_contact_confirmed='false'),
                        dict(camera_height_source=''),dict(reference_uncertainty_m='-1'),dict(reference_latitude='91')]:
            with self.subTest(changes=changes),self.assertRaises(ValueError):validate_reference_rows([fixture('ground',**changes)],IMAGE,'ground')

    def test_cli_rejects_draft_without_creating_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'must_not_exist.json'
            run=subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_hpwren_bearings.py'),'--references',
                str(ROOT/'artifacts/m5_usgs_review/assistant_visual_annotation_DRAFT.csv'),'--output',str(output)],
                capture_output=True,text=True)
            self.assertNotEqual(run.returncode,0);self.assertIn('reviewed_independent',run.stderr)
            self.assertFalse(output.exists())

    def test_angular_cli_reports_nominal_only_for_synthetic_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            refs=Path(tmp)/'synthetic.csv';output=Path(tmp)/'nominal.json';write_csv(refs,[fixture()])
            run=subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_hpwren_bearings.py'),
                '--references',str(refs),'--output',str(output)],capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr);d=json.loads(output.read_text())
            self.assertEqual(d['n'],1);self.assertFalse(d['field_validated'])
            self.assertFalse(d['reference_uncertainty_propagated']);self.assertIn('not_field_certification',d['criterion_2_degrees_status'])
            self.assertEqual(len(d['reference_file_sha256']),64)

    def test_ground_report_keeps_failed_intersections(self):
        from scripts.evaluate_m5_ground import main
        with tempfile.TemporaryDirectory() as tmp:
            refs=Path(tmp)/'synthetic.csv';output=Path(tmp)/'nominal.json'
            write_csv(refs,[fixture('ground'),fixture('ground',reference_id='SECOND-SYNTHETIC',pixel_x='1600')])
            with patch.object(sys,'argv',['evaluate_m5_ground','--references',str(refs),'--output',str(output)]),\
                 patch('scripts.evaluate_m5_ground.ground_intersection',side_effect=[
                    dict(status='modeled_ground_intersection',latitude=33.35,longitude=-116.92),
                    dict(status='no_intersection')]),contextlib.redirect_stdout(io.StringIO()):main()
            d=json.loads(output.read_text());self.assertEqual((d['n'],d['located'],d['failed']),(2,1,1))
            self.assertFalse(d['field_validated']);self.assertEqual(d['median_error_m'],0)

if __name__=='__main__':unittest.main()
