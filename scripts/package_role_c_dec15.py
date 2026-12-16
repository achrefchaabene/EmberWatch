"""Package the evidence/report supplement without replacing the December 14 delivery."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT=Path(__file__).resolve().parents[1]

def main():
    names=['docs/EmberWatch_Role_C_Actualisation_20261215_AR_FR.docx',
           'docs/TUNISIA_CASE_2023.md','docs/ROLE_C_DELIVERY_STATUS.md',
           'docs/ROLE_C_ACCEPTANCE_DEMO.md','docs/WFTS_EXPLANATIONS.md',
           'docs/M6_WFTS_MODEL_CARD.md','scripts/acquire_tunisia_sentinel_pair.py',
           'scripts/create_role_c_current_report.py','scripts/package_role_c_dec15.py']
    for folder in ['artifacts/tunisia_case_2023/sentinel2','artifacts/wfts_explanations_final']:
        names.extend(p.relative_to(ROOT).as_posix() for p in sorted((ROOT/folder).rglob('*')) if p.is_file())
    hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names}
    target=ROOT/'artifacts/EmberWatch_Role_C_Supplement_20261215.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for n in names:z.write(ROOT/n,n)
        z.writestr('checksums.json',json.dumps(hashes,indent=2))
        z.writestr('README.txt',
            'Role C supplement, 15 December 2026. Complements the December 14 integration delivery.\n'
            'Includes current Arabic/French Word report, acceptance/demo plan, received frozen WFTS explanation outputs,\n'
            'and matched Sentinel-2 before/after COG windows with SCL, metadata, hashes and descriptive dNBR.\n'
            'These are bounded public COG windows, not complete SAFE products or the 48 GB WFTS archive.\n'
            'The case is qualitative and belongs to the Tunisian selection period; no independent forecast accuracy is claimed.\n'
            'M5 field accuracy and real Role A/Role B platform integration remain pending. No retraining.\n')
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for n,h in hashes.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
    print(json.dumps({'path':str(target),'bytes':target.stat().st_size,'files':len(names)+2}))

if __name__=='__main__':main()
