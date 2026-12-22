import csv
import hashlib
import json
import runpy
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "prepare_m1_camera_pilot.py"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def pilot(tmp_path):

    images = tmp_path / "images"
    images.mkdir()

    manifest = tmp_path / "images.csv"
    camera = tmp_path / "camera.csv"
    source = tmp_path / "fake_m3.py"
    output = tmp_path / "report.json"

    rows = []
    assignments = []

    configurations = [
        ("20160604_FIRE_rm-n-mobo-c",
         "rm", "CAMERA_DEV", 1465065600),
        ("20160619_FIRE_pi-s-mobo-c",
         "pi", "CAMERA_HOLDOUT", 1466359567),
    ]

    for sid, station, split, start in configurations:

        assignments.append({
            "sequence_id": sid,
            "station_group": station,
            "camera_pilot_split": split,
        })

        folder = images / sid
        folder.mkdir()

        for i in range(2):

            timestamp = start + 60*i
            filename = f"{timestamp}_{60*i:+06d}.jpg"
            path = folder / filename

            Image.new(
                "RGB",
                (320, 240),
                (50+i*30, 100, 150)
            ).save(path)

            rows.append({
                "sequence_id": sid,
                "filename": filename,
                "timestamp_utc": datetime.fromtimestamp(
                    timestamp, timezone.utc
                ).isoformat(),
                "relative_seconds": 60*i,
                "width": 320,
                "height": 240,
                "image_path": f"{sid}/{filename}",
                "image_sha256": hashlib.sha256(
                    path.read_bytes()
                ).hexdigest(),
                "split": "train",
                "camera_pilot_split": split,
                "station_group": station,
                "smoke_present": "",
                "event_day": sid[:8],
            })

    write_csv(manifest, rows)
    write_csv(camera, assignments)

    source.write_text(
        """
import torch

H = 1024
W = 1536
TILE = 256
N_TILES = 24

def frame_to_tiles(frame):
    return torch.stack([
        frame[0, :, y:y+256, x:x+256]
        for y in range(0, 1024, 256)
        for x in range(0, 1536, 256)
    ])

def causal_windows(sequence_ids, T):
    out = []
    start = 0
    for i, sid in enumerate(sequence_ids):
        if i == 0 or sid != sequence_ids[i-1]:
            start = i
        out.append([
            max(start, i-T+1+j)
            for j in range(T)
        ])
    return torch.tensor(out)
""",
        encoding="utf-8"
    )

    return {
        "rows": rows,
        "manifest": manifest,
        "camera": camera,
        "source": source,
        "images": images,
        "output": output,
    }


def run_preparation(pilot, monkeypatch):

    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT),
        "--manifest", str(pilot["manifest"]),
        "--images-root", str(pilot["images"]),
        "--camera-manifest", str(pilot["camera"]),
        "--m3-source", str(pilot["source"]),
        "--output", str(pilot["output"]),
    ])

    runpy.run_path(str(SCRIPT), run_name="__main__")


def test_valid_preparation(pilot, monkeypatch):

    run_preparation(pilot, monkeypatch)

    report = json.loads(
        pilot["output"].read_text(encoding="utf-8")
    )

    assert report["status"] == "PASS"
    assert report["frames"] == 4
    assert report["sequences"] == 2
    assert report["tiles"] == 96
    assert report["windows"] == 4

    assert report["split_distribution"] == {
        "CAMERA_DEV": 2,
        "CAMERA_HOLDOUT": 2
    }

    assert all(
        s["smoke_present"] is None
        for s in report["samples"]
    )

    assert report["samples"][2]["window_indices"] == [2]*5


def test_nontrain_rejected(pilot, monkeypatch):

    pilot["rows"][0]["split"] = "test"

    write_csv(
        pilot["manifest"], pilot["rows"]
    )

    with pytest.raises(ValueError, match="Non-TRAIN"):
        run_preparation(pilot, monkeypatch)

    assert not pilot["output"].exists()


def test_frozen_split_mismatch(pilot, monkeypatch):

    pilot["rows"][0]["camera_pilot_split"] = "CAMERA_FIT"

    write_csv(
        pilot["manifest"], pilot["rows"]
    )

    with pytest.raises(ValueError, match="Frozen split mismatch"):
        run_preparation(pilot, monkeypatch)

    assert not pilot["output"].exists()


def test_station_mismatch(pilot, monkeypatch):

    pilot["rows"][0]["station_group"] = "wrong"

    write_csv(
        pilot["manifest"], pilot["rows"]
    )

    with pytest.raises(ValueError, match="Station mismatch"):
        run_preparation(pilot, monkeypatch)

    assert not pilot["output"].exists()


def test_image_hash_mismatch(pilot, monkeypatch):

    pilot["rows"][0]["image_sha256"] = "0"*64

    write_csv(
        pilot["manifest"], pilot["rows"]
    )

    with pytest.raises(ValueError, match="Image hash mismatch"):
        run_preparation(pilot, monkeypatch)

    assert not pilot["output"].exists()


def test_existing_output_preserved(pilot, monkeypatch):

    pilot["output"].write_text(
        "ORIGINAL", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Output already exists"):
        run_preparation(pilot, monkeypatch)

    assert pilot["output"].read_text(
        encoding="utf-8"
    ) == "ORIGINAL"


def test_invalid_causal_windows_rejected(pilot, monkeypatch):

    source = pilot["source"]

    content = source.read_text(encoding="utf-8")

    content = content.replace(
        "return torch.tensor(out)",
        "return torch.zeros_like(torch.tensor(out))"
    )

    source.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid causal window"):
        run_preparation(pilot, monkeypatch)

    assert not pilot["output"].exists()
