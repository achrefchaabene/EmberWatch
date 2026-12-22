"""Consolidate M5 software changes, official evidence and explicitly draft annotation."""
import csv
import hashlib
import html
import json
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    folder=ROOT/'artifacts/m5_usgs_review'
    raw=(folder/'assistant_visual_annotation_DRAFT.csv').read_bytes()
    diagnostic=json.loads((folder/'assistant_visual_diagnostic.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(raw).hexdigest()==diagnostic['annotation_sha256']
    rows=list(csv.DictReader(raw.decode('utf-8-sig').splitlines()))
    assert len(rows)==1 and rows[0]['review_status']=='pending_independent_review'
    marks={r['reference_id'].removeprefix('GNIS-'):{'x':float(r['pixel_x']),'y':float(r['pixel_y'])} for r in rows}
    page=(folder/'comparison.html').read_text(encoding='utf-8')
    assert 'const marks={};' in page
    page=page.replace('const marks={};','const marks='+json.dumps(marks)+';')
    page=page.replace('<h1>M5 — Comparaison photo / carte USGS</h1>',
        '<h1>M5 — Annotation provisoire à revoir</h1><p class="notice">Un seul candidat annoté par l’assistant : San Jacinto Peak, pixel (2202, 974). Identité non confirmée indépendamment. Les deux sommets proches restent non annotés. Cette copie est modifiable ; le CSV figé original est conservé séparément.</p>')
    page=page.replace('id="reviewer" placeholder','id="reviewer" value="'+html.escape(rows[0]['independent_reviewer'],quote=True)+'" placeholder')
    (folder/'comparison_annotated_DRAFT.html').write_text(page,encoding='utf-8')
    names=['docs/M5_FINAL_REVIEW_STATE.md','docs/M5_REFERENCE_AUDIT.md',
        'docs/M5_USGS_REFERENCE_COMPARISON.md','docs/M5_VISUAL_ANNOTATION_REVIEW.md',
        'docs/contracts/M5_ALERT_HANDOFF.md','docs/ROLE_C_DELIVERY_STATUS.md',
        'scripts/evaluate_hpwren_bearings.py','scripts/evaluate_m5_ground.py',
        'scripts/audit_m5_references.py','scripts/acquire_m5_usgs_references.py',
        'scripts/build_m5_usgs_comparison.py','scripts/check_m5_usgs_comparison.cjs',
        'scripts/package_m5_review.py','tests/test_m5_reference_validation.py']
    names += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'src/geospatial').glob('*.py'))]
    for directory in ['artifacts/m5_usgs_review','artifacts/m5_reference_review']:
        names += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/directory).iterdir())
                  if p.is_file() and not p.name.startswith('comparison_desktop') and not p.name.startswith('comparison_mobile')]
    names += ['artifacts/hpwren/'+n for n in ['image_manifest.json','boucher_hill_north_profile.json','terrain_case.json','terrain_sources.json']]
    names=list(dict.fromkeys(names))
    hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}
    target=ROOT/'artifacts/EmberWatch_M5_Ready_For_Review_20261215.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for name in names:z.write(ROOT/name,name)
        z.writestr('checksums.json',json.dumps(hashes,indent=2))
        z.writestr('README.txt',
            'M5 consolidated review package, 15 December 2026.\n'
            'Read docs/M5_FINAL_REVIEW_STATE.md.\n'
            'Open artifacts/m5_usgs_review/comparison_annotated_DRAFT.html offline.\n'
            'One provisional annotation; ZERO accepted angular/ground references; <=2 degrees not established.\n'
            'Metrics scripts now reject pending/unreviewed/pose-fitting references and incomplete provenance.\n'
            'Code supplements the existing EmberWatch checkout; local DEM files and Python dependencies are not included.\n'
            'Tests use synthetic fixtures only. This package is not evidence of field validation.\n')
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for name,digest in hashes.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
    print(json.dumps(dict(package=str(target),bytes=target.stat().st_size,files=len(names)+2)))

if __name__=='__main__':main()
