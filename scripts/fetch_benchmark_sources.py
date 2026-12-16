"""Cache bounded official source files; no downloaded code is executed."""
from pathlib import Path
import requests,json
root=Path(__file__).resolve().parents[1];out=root/'artifacts/benchmark_sources';out.mkdir(parents=True,exist_ok=True)
wfts_ref='f62dc49f2c2a6d249c071533ae5340c0d01bfb95'
urls={
'ndws_README.md':'https://raw.githubusercontent.com/google-research/google-research/master/simulation_research/next_day_wildfire_spread/README.md',
'ndws_dataset.py':'https://raw.githubusercontent.com/google-research/google-research/master/simulation_research/next_day_wildfire_spread/dataset.py',
'wfts_README.md':f'https://raw.githubusercontent.com/SebastianGer/WildfireSpreadTS/{wfts_ref}/README.md',
'wfts_dataset.py':f'https://raw.githubusercontent.com/SebastianGer/WildfireSpreadTS/{wfts_ref}/src/dataloader/FireSpreadDataset.py',
'wfts_datamodule.py':f'https://raw.githubusercontent.com/SebastianGer/WildfireSpreadTS/{wfts_ref}/src/dataloader/FireSpreadDataModule.py',
'wfts_utils.py':f'https://raw.githubusercontent.com/SebastianGer/WildfireSpreadTS/{wfts_ref}/src/dataloader/utils.py',
'zenodo_record.json':'https://zenodo.org/api/records/8006177'}
for name,url in urls.items():
 p=out/name
 if not p.exists():
  r=requests.get(url,timeout=60)
  if r.status_code==404:print('Missing optional source',name,flush=True);continue
  r.raise_for_status();p.write_bytes(r.content)
 print(name,p.stat().st_size,flush=True)
if (out/'zenodo_record.json').exists():
 obj=json.loads((out/'zenodo_record.json').read_text(encoding='utf-8'))
 print(json.dumps([{'key':f['key'],'size':f['size'],'checksum':f.get('checksum'),'url':f['links'].get('self')} for f in obj['files']],indent=2))
