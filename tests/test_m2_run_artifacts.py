"""Regression tests for selecting, evaluating and exporting saved M2 runs."""
import hashlib
import json
from pathlib import Path

import pytest

from src.detection.run_artifacts import export_bundle, locate_weights


def checkpoint(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fixture checkpoint, never loaded")
    return path.resolve()


def test_prefer_local_checkpoint_and_accept_flat_attached_export(tmp_path):
    local, attached = tmp_path/'runs', tmp_path/'input'
    saved = checkpoint(attached/'previous'/'m2_smoke_best.pt')
    assert locate_weights(local, attached) == saved
    current = checkpoint(local/'m2'/'yolo_smoke'/'weights'/'best.pt')
    assert locate_weights(local, attached) == current


def test_ambiguous_checkpoints_require_explicit_selection(tmp_path):
    one = checkpoint(tmp_path/'input'/'v1'/'m2_smoke_best.pt')
    checkpoint(tmp_path/'input'/'v2'/'m2_smoke_best.pt')
    with pytest.raises(ValueError, match='Multiple checkpoints'):
        locate_weights(tmp_path/'runs', tmp_path/'input')
    assert locate_weights(tmp_path/'runs', tmp_path/'input', one) == one


def test_missing_checkpoint_fails_instead_of_training(tmp_path):
    with pytest.raises(FileNotFoundError):
        locate_weights(tmp_path/'runs', tmp_path/'input')
    with pytest.raises(FileNotFoundError):
        locate_weights(tmp_path, tmp_path, tmp_path/'missing.pt')


def export_files(tmp_path):
    weights = checkpoint(tmp_path/'input'/'m2_smoke_best.pt')
    data, artifacts = tmp_path/'data', tmp_path/'artifacts'
    data.mkdir(); artifacts.mkdir()
    (data/'split_report.json').write_text('{}')
    config = tmp_path/'train.yaml'; config.write_text('model: fixture')
    metrics = dict(weights=str(weights), weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                   split='test', test={'all':{'map50':.5}})
    (artifacts/'m2_metrics.json').write_text(json.dumps(metrics))
    return weights, data, config, artifacts


def test_export_records_checksums_and_missing_optional_files(tmp_path):
    files = export_files(tmp_path)
    manifest = export_bundle(*files, tmp_path/'delivery')
    record = json.loads(manifest.read_text())
    assert len(record['files_sha256']) == 4
    assert 'm2_training_curves.csv' in record['optional_missing']
    for name, digest in record['files_sha256'].items():
        assert hashlib.sha256((manifest.parent/name).read_bytes()).hexdigest() == digest


def test_export_rejects_missing_metrics_or_changed_checkpoint(tmp_path):
    files = export_files(tmp_path)
    files[0].write_bytes(b'changed after evaluation')
    with pytest.raises(ValueError, match='changed after evaluation'):
        export_bundle(*files, tmp_path/'delivery')
    (files[3]/'m2_metrics.json').unlink()
    with pytest.raises(FileNotFoundError, match='Required M2 outputs'):
        export_bundle(*files, tmp_path/'delivery')
    assert not (tmp_path/'delivery').exists()


def test_export_rejects_metrics_for_another_run(tmp_path):
    files = export_files(tmp_path)
    other = checkpoint(tmp_path/'other.pt')
    metrics = json.loads((files[3]/'m2_metrics.json').read_text())
    metrics['weights'] = str(other)
    (files[3]/'m2_metrics.json').write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match='selected checkpoint'):
        export_bundle(*files, tmp_path/'delivery')


def test_changed_notebook_cells_compile_and_default_to_evaluation():
    notebook = Path(__file__).resolve().parents[1]/'notebooks/02_m2_train_yolo_kaggle.ipynb'
    cells = json.loads(notebook.read_text(encoding='utf-8'))['cells']
    code = [''.join(c['source']) for c in cells if c['cell_type']=='code']
    selected = [c for c in code if c.startswith(('# 3c)', '# 8)', '# 8b)', '# 9)', '# 11)'))]
    assert len(selected) == 5
    for source in selected:
        compile(source, 'notebook-cell', 'exec')
    assert 'RUN_TRAINING = False' in next(c for c in selected if c.startswith('# 8)'))
    assert 'check=True' in next(c for c in selected if c.startswith('# 9)'))
