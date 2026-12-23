"""Pytest session defaults (writable Ultralytics config directory when unset)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

if not os.environ.get("YOLO_CONFIG_DIR"):
    _cfg_dir = Path(tempfile.gettempdir()) / "emberwatch_ultralytics"
    _cfg_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(_cfg_dir)
