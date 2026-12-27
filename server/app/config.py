"""Settings. Every value can be overridden with an environment variable NAV_<NAME>."""
import os
from pathlib import Path


def _f(name: str, default: float) -> float:
    return float(os.environ.get(f"NAV_{name}", default))


DATA_DIR = Path(os.environ.get("NAV_DATA_DIR", "data"))
API_KEY = os.environ.get("NAV_API_KEY", "")  # empty = no key needed
DEPTH_MODEL = os.environ.get("NAV_DEPTH_MODEL", "mapanything")  # or depthpro2-s, -b, -l, -h
# MapAnything lives outside the server, with its own Python environment (.venv) and weights (model)
MAPANYTHING_DIR = Path(os.environ.get("NAV_MAPANYTHING_DIR",
                                      Path(__file__).resolve().parents[3] / "navguide-mapanything"))
MAPANYTHING_VIEWS = int(_f("MAPANYTHING_VIEWS", 32))  # pictures seen together; more needs more memory

# Walkable grid
CELL_M = _f("CELL_M", 0.10)
CLEARANCE_M = _f("CLEARANCE_M", 0.40)      # kept between the person's centre and obstacles
HEAD_M = _f("HEAD_M", 2.0)                 # things above this are ignored
STEP_M = _f("STEP_M", 0.15)                # higher than this above the floor = obstacle
DEPTH_MIN_M = _f("DEPTH_MIN_M", 0.3)
DEPTH_MAX_M = _f("DEPTH_MAX_M", 5.0)       # monocular depth is unreliable beyond this indoors

# Localization acceptance
MIN_INLIERS = int(_f("MIN_INLIERS", 30))
MAX_REPROJ_PX = _f("MAX_REPROJ_PX", 4.0)
MAX_TILT_DEG = _f("MAX_TILT_DEG", 5.0)     # map "up" and phone "up" must agree
