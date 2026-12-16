"""Run the selected WFTS checkpoint on an NPZ with raw and dates arrays."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.benchmarks.deployment import WFTSForecast


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,default=Path('bundle'))
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu');a=p.parse_args()
    with np.load(a.input,allow_pickle=False) as data:
        result=WFTSForecast(a.bundle,a.device).predict(data['raw'],data['dates'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,probability=result['probability'],alert=result['alert'])
    metadata={k:v for k,v in result.items() if k not in ['probability','alert']}
    metadata['georeferenced']=False
    metadata['limitation']='Array output only. A CRS and affine transform from the original scene are required before map placement.'
    a.output.with_suffix('.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(metadata))


if __name__=='__main__':main()
