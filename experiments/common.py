"""Repository paths and the two optional upstream source trees."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = Path(os.getenv("PROBESHARE_VENDOR", ROOT / "vendor")).resolve()
CHECKPOINTS = Path(os.getenv("PROBESHARE_CHECKPOINTS", ROOT / "checkpoints")).resolve()
WORK = ROOT / "work"
DATA = ROOT / "data"


def configure_upstream():
    """Register the official simulator wrappers before importing RoboJEPA."""
    upstream = VENDOR / "robo_jepa"
    if not (upstream / "app/robo_jepa/world_model.py").is_file():
        raise FileNotFoundError(f"Missing RoboJEPA under {upstream}. See docs/evaluation.md.")
    for entry in (upstream, upstream / "scripts/deployment"):
        if str(entry) not in sys.path:
            sys.path.insert(0, str(entry))
    os.environ["VJEPA2_HUB_REPO"] = str(VENDOR / "vjepa2")
    os.environ.setdefault("WANDB_MODE", "disabled")


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
