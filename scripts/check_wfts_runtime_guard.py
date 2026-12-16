"""Exercise generated notebook timeout handling without starting training."""
import json
from pathlib import Path
import subprocess
from unittest.mock import MagicMock,patch

ROOT=Path(__file__).resolve().parents[1]


def main():
    nb=json.loads((ROOT/'notebooks/EmberWatch_WFTS_INPUT_convlstm_d3_bce.ipynb').read_text(encoding='utf-8'))
    source=''.join(nb['cells'][5]['source'])
    scope=dict(ROOT=ROOT,Path=Path,ARCHIVE=ROOT/'artifacts/wfts_recovery/EmberWatch_WFTS_recovery_d3_epoch15.zip',
               OUTPUT=ROOT/'artifacts/benchmark_smoke',MAX_NEW_EXPERIMENTS=1,NOTEBOOK_STARTED=0)
    for scenario in ['complete','timeout','expired','failure']:
        process=MagicMock()
        process.wait.side_effect=[subprocess.TimeoutExpired('synthetic',1),0] if scenario=='timeout' else None
        process.wait.return_value=3 if scenario=='failure' else 0
        with patch('subprocess.Popen',return_value=process) as launch,patch('time.monotonic',return_value=40000 if scenario=='expired' else 1):
            try:exec(compile(source,'notebook_training_guard','exec'),dict(scope))
            except subprocess.CalledProcessError:
                assert scenario=='failure'
            else:assert scenario!='failure'
            if scenario=='expired':launch.assert_not_called()
            else:launch.assert_called_once()
            if scenario=='timeout':process.terminate.assert_called_once()
    print('PASS: completion, timeout packaging path, expired budget, real error propagation')


if __name__=='__main__':main()
