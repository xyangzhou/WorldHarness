"""Packaged robot defaults and prompt resources. Used by worldharness scene."""
from importlib.util import find_spec
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_ROOT = ROOT / "defaults"


def _esi_root():
    configured = os.environ.get("WORLDHARNESS_ESI_ROOT") or os.environ.get("WORLDLEAGUE_ESI_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    local = Path("ESI").resolve()
    if (local / "src/active_explore/pipeline.py").is_file():
        return local
    league = find_spec("worldleague")
    if league and league.origin:
        packaged = Path(league.origin).resolve().parent / "third_party/esi"
        if (packaged / "src/active_explore/pipeline.py").is_file():
            return packaged
    return local


ESI_ROOT = _esi_root()


def write_json(path, value):
    import json
    path.write_text(json.dumps(value, indent=2) + "\n")
