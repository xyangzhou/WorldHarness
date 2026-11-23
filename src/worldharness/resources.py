"""Packaged robot defaults and prompt resources. Used by worldharness scene."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_ROOT = ROOT / "defaults"
ESI_ROOT = Path(os.environ.get("WORLDHARNESS_ESI_ROOT") or os.environ.get("WORLDLEAGUE_ESI_ROOT") or "ESI").resolve()


def write_json(path, value):
    import json
    path.write_text(json.dumps(value, indent=2) + "\n")
