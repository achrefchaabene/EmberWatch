"""Select an unambiguous M2 checkpoint and export an auditable evaluation bundle."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil


def locate_weights(local_root: Path, input_root: Path, explicit: str | Path | None = None) -> Path:
    """Prefer the local run over attached inputs; require a choice when ambiguous."""
    if explicit:
        selected = Path(explicit).expanduser().resolve()
        if not selected.is_file():
            raise FileNotFoundError(f"Selected weights do not exist: {selected}")
        return selected
    for root in (local_root, input_root):
        candidates = set(root.rglob("yolo_smoke/weights/best.pt"))
        candidates.update(root.rglob("m2_smoke_best.pt"))
        candidates = sorted({p.resolve() for p in candidates if p.is_file()})
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise ValueError("Multiple checkpoints found; set WEIGHTS explicitly:\n" +
                             "\n".join(str(p) for p in candidates))
    raise FileNotFoundError("No M2 checkpoint found. Attach previous outputs or explicitly enable training.")


def export_bundle(weights: Path, data_root: Path, config: Path, artifacts: Path, output: Path) -> Path:
    """Require core files and bind their metrics to the selected checkpoint digest."""
    weights = weights.resolve()
    metrics_file = artifacts / "m2_metrics.json"
    required = {"m2_smoke_best.pt": weights, "m2_metrics.json": metrics_file,
                "m2_split_report.json": data_root / "split_report.json",
                "m2_yolo_kaggle.yaml": config}
    missing = [str(p) for p in required.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Required M2 outputs missing:\n" + "\n".join(missing))
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    if metrics.get("split") != "test" or not metrics.get("test", {}).get("all"):
        raise ValueError("No completed aggregate TEST evaluation found")
    evaluated = Path(metrics.get("weights", "")).resolve()
    if not evaluated.is_file() or evaluated != weights:
        raise ValueError("Metrics do not refer to the selected checkpoint; rerun evaluation first")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if metrics.get("weights_sha256") != digest:
        raise ValueError("Checkpoint changed after evaluation; rerun evaluation first")
    output.mkdir(parents=True, exist_ok=True)
    # Exported checkpoints may have flat sibling filenames rather than a training run tree.
    run_dir = weights.parent.parent if weights.parent.name == "weights" else weights.parent
    optional = {"m2_run_config.json": [run_dir / "run_config.json", run_dir / "m2_run_config.json"],
                "m2_training_curves.csv": [run_dir / "results.csv", run_dir / "m2_training_curves.csv"]}
    files = dict(required)
    omitted = []
    for name, candidates in optional.items():
        found = next((p for p in candidates if p.is_file()), None)
        if found:
            files[name] = found
        else:
            omitted.append(name)
    inventory = {}
    for name, source in files.items():
        target = output / name
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        inventory[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest = output / "m2_export_manifest.json"
    manifest.write_text(json.dumps({"weights_sha256": digest, "files_sha256": inventory,
                                    "optional_missing": omitted,
                                    "test_inference": metrics.get("metric_inference"),
                                    "throughput_status": metrics.get("throughput_status")}, indent=2),
                        encoding="utf-8")
    return manifest
