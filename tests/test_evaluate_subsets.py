"""Tests for the per-subset test evaluation (no GPU, no weights: only the subset building)."""

import zlib
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from src.detection.evaluate import build_subsets


def _img(path: Path, seed: int) -> None:
    """Random, reproducible image (distinct seeds -> distinct scenes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 256, (12, 16, 3), dtype=np.uint8).repeat(10, 0).repeat(10, 1)).save(path)


def _dataset(root: Path) -> Path:
    """Processed layout: images/<split>/<source>__name.jpg + labels/<split>/<...>.txt + data.yaml."""
    for split, names in {"train": ["dfire__a", "dfire__b", "hpwren__h1"],
                         "test": ["dfire__a_copy", "dfire__new", "hpwren__h2"]}.items():
        for n in names:
            seed = zlib.crc32(n.replace("_copy", "").encode())  # a_copy == a (same scene)
            _img(root / "images" / split / f"{n}.jpg", seed)
            (root / "labels" / split).mkdir(parents=True, exist_ok=True)
            (root / "labels" / split / f"{n}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (root / "images" / "val").mkdir(parents=True, exist_ok=True)
    data = root / "data.yaml"
    data.write_text(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: smoke\n")
    return data


def test_subsets_split_test_by_source_and_drop_seen_scenes(tmp_path):
    data = _dataset(tmp_path / "m2")
    subsets = build_subsets(data, tmp_path / "out")

    counts = {k: n for k, (_, n) in subsets.items()}
    assert counts == {"all": 3, "dfire": 2, "hpwren": 1, "dfire_dhash_disjoint": 1}

    # The unseen-scene list keeps only the new D-Fire scene, not the copy of a train image
    sub_yaml = yaml.safe_load(subsets["dfire_dhash_disjoint"][0].read_text())
    listed = Path(sub_yaml["test"]).read_text().split()
    assert [Path(p).name for p in listed] == ["dfire__new.jpg"]
    # Train/val/names are kept so Ultralytics accepts the file
    assert sub_yaml["names"] == {0: "smoke"} and sub_yaml["train"] == "images/train"


def test_unseen_subset_can_be_skipped(tmp_path):
    data = _dataset(tmp_path / "m2")
    assert "dfire_dhash_disjoint" not in build_subsets(data, tmp_path / "out", unseen=False)


def test_listed_paths_keep_processed_labels_when_images_are_symlinks(tmp_path):
    """Regression: the lists must point INSIDE the processed dataset, not at the raw files.

    The processed images are symlinks to the raw datasets. Following the link sent the
    evaluation to the raw D-Fire labels (smoke + fire boxes), which made the test scores wrong.
    """
    raw = tmp_path / "raw" / "images" / "test"
    _img(raw / "WEB1.jpg", 1)
    (tmp_path / "raw" / "labels" / "test").mkdir(parents=True)
    (tmp_path / "raw" / "labels" / "test" / "WEB1.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")

    root = tmp_path / "m2"
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    link = root / "images" / "test" / "dfire__WEB1.jpg"
    try:
        link.symlink_to(raw / "WEB1.jpg")
    except OSError as exc:
        pytest.skip(f"Symlink creation unavailable on this host: {exc}")
    (root / "labels" / "test" / "dfire__WEB1.txt").write_text("0 0.5 0.5 0.2 0.2\n")  # smoke only
    data = root / "data.yaml"
    data.write_text(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: smoke\n")

    sub_yaml = yaml.safe_load(build_subsets(data, tmp_path / "out", unseen=False)["all"][0].read_text())
    listed = Path(sub_yaml["test"]).read_text().split()
    assert listed == [str(link)]
    # Ultralytics rule: label path = image path with /images/ -> /labels/ and .txt suffix
    parts = Path(listed[0]).parts
    idx = parts.index("images")
    label = Path(*parts[:idx], "labels", *parts[idx+1:]).with_suffix(".txt")
    assert label.read_text() == "0 0.5 0.5 0.2 0.2\n"


def test_validation_duplicates_are_excluded_from_diagnostic(tmp_path):
    data = _dataset(tmp_path / 'm2')
    # Even a differently named/cross-source selection-validation image is a reference.
    import shutil
    shutil.copyfile(data.parent/'images/test/dfire__new.jpg',
                    data.parent/'images/val/hpwren__same_scene.jpg')
    subsets = build_subsets(data, tmp_path/'out')
    assert 'dfire_dhash_disjoint' not in subsets
    assert subsets['all'][1] == 3


def test_relative_yaml_root_nested_images_and_paths_with_spaces(tmp_path, monkeypatch):
    data = _dataset(tmp_path/'dataset with spaces')
    text = yaml.safe_load(data.read_text())
    relocated = tmp_path/'configs'/'data.yaml';relocated.parent.mkdir()
    text['path'] = '../dataset with spaces'
    relocated.write_text(yaml.safe_dump(text))
    _img(data.parent/'images/test/nested/hpwren__extra.PNG', 9123)
    monkeypatch.chdir(tmp_path)
    subsets = build_subsets(Path('configs/data.yaml'), Path('output folder'), unseen=False)
    subset = yaml.safe_load(subsets['all'][0].read_text())
    assert subset['path'] == str(data.parent)
    listed = Path(subset['test']).read_text().splitlines()
    assert len(listed) == 4 and all(Path(p).is_file() for p in listed)


def test_empty_test_and_corrupt_hash_reference_fail_explicitly(tmp_path):
    data = _dataset(tmp_path/'m2')
    (data.parent/'images/train/dfire__broken.jpg').write_bytes(b'broken')
    with pytest.raises(ValueError, match='Cannot hash reference'):
        build_subsets(data, tmp_path/'out')
    text = yaml.safe_load(data.read_text());text['test'] = 'images/val'
    data.write_text(yaml.safe_dump(text))
    with pytest.raises(ValueError, match='no images'):
        build_subsets(data, tmp_path/'out', unseen=False)


def test_metrics_survive_optional_timing_failure(tmp_path, monkeypatch):
    import json
    import sys
    from src.detection import evaluate
    data = _dataset(tmp_path/'m2')
    weights = tmp_path/'best.pt';weights.write_bytes(b'fixture')
    output = tmp_path/'results.json'
    monkeypatch.setattr(sys, 'argv', ['evaluate', '--weights', str(weights), '--data', str(data), '--out', str(output)])
    monkeypatch.setattr(evaluate, 'evaluate_map', lambda *a: dict(map50=.6, map50_95=.4, precision=.7, recall=.5))
    def fail_timing(*args):
        raise RuntimeError('timing dependency failed')
    monkeypatch.setattr(evaluate, 'benchmark', fail_timing)
    with pytest.raises(RuntimeError, match='timing dependency'):
        evaluate.main()
    result = json.loads(output.read_text())
    assert result['test']['all']['images'] == 3
    assert result['throughput_status'] == 'pending'
    assert result['metric_inference'] == 'ultralytics_full_frame_without_sahi'
    assert result['dhash_diagnostic']['proves_camera_or_event_holdout'] is False


def test_negative_benchmark_count_is_rejected(tmp_path, monkeypatch):
    import sys
    from src.detection import evaluate
    monkeypatch.setattr(sys, 'argv', ['evaluate', '--weights', 'unused.pt', '--data', 'unused.yaml', '--bench-images', '-1'])
    with pytest.raises(SystemExit):
        evaluate.main()
