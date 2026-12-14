"""Tests for the per-subset test evaluation (no GPU, no weights: only the subset building)."""

import zlib
from pathlib import Path

import numpy as np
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
    assert counts == {"all": 3, "dfire": 2, "hpwren": 1, "dfire_unseen_scenes": 1}

    # The unseen-scene list keeps only the new D-Fire scene, not the copy of a train image
    sub_yaml = yaml.safe_load(subsets["dfire_unseen_scenes"][0].read_text())
    listed = Path(sub_yaml["test"]).read_text().split()
    assert [Path(p).name for p in listed] == ["dfire__new.jpg"]
    # Train/val/names are kept so Ultralytics accepts the file
    assert sub_yaml["names"] == {0: "smoke"} and sub_yaml["train"] == "images/train"


def test_unseen_subset_can_be_skipped(tmp_path):
    data = _dataset(tmp_path / "m2")
    assert "dfire_unseen_scenes" not in build_subsets(data, tmp_path / "out", unseen=False)
