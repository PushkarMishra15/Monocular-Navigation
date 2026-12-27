"""Depth models. Used only when a map is built, so navigation needs no GPU."""
import json
import subprocess
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np

from . import config


class DepthPro2Estimator:
    def __init__(self, name: str = config.DEPTH_MODEL):
        self.name, self._model, self._lock = name, None, threading.Lock()

    def infer(self, rgb: np.ndarray, f_px: float, key: str) -> np.ndarray:
        """Metric depth (H, W) along the optical axis. `key` identifies the keyframe."""
        with self._lock:
            if self._model is None:
                try:
                    from depth_pro_2 import create_model_and_transforms
                except ImportError as e:
                    raise RuntimeError(
                        "Depth Pro 2 is not installed: pip install -r requirements-depth.txt"
                    ) from e
                self._model, self._transform = create_model_and_transforms(self.name)
            x = self._transform(np.ascontiguousarray(rgb))
            return self._model.infer(x, f_px=f_px)["depth"].float().cpu().numpy()


class MapAnythingEstimator:
    """Depth of many pictures together, using their ARCore poses.

    Runs in a separate process: its packages clash with the server's, and its memory (about 10 GB)
    is given back when it ends.
    """
    name = "mapanything"

    def __init__(self, folder: Path = config.MAPANYTHING_DIR):
        self.folder, self._lock = Path(folder), threading.Lock()

    def infer_all(self, pictures, frames, piece):
        """Yields (i, depth) for every picture. Poses are only comparable inside one piece of the walk."""
        python, model = self.folder / ".venv/bin/python", self.folder / "model"
        if not python.exists() or not (model / "model.safetensors").exists():
            raise RuntimeError(f"MapAnything is not installed in {self.folder}; see the README")
        with self._lock, tempfile.TemporaryDirectory() as tmp:
            tmp, views = Path(tmp), []
            for i, (img, f) in enumerate(zip(pictures, frames)):
                cv2.imwrite(str(tmp / f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                views.append(dict(id=i, image=str(tmp / f"{i:05d}.jpg"),
                                  K=f["K"].tolist(), R=f["R"].tolist(), C=f["C"].tolist()))
            groups = []
            for p in sorted(set(piece)):
                own = [v for v, q in zip(views, piece) if q == p]
                parts = -(-len(own) // config.MAPANYTHING_VIEWS)
                groups += [own[len(own) * k // parts:len(own) * (k + 1) // parts] for k in range(parts)]
            (tmp / "job.json").write_text(json.dumps(dict(out=str(tmp), groups=groups)))
            run = subprocess.run([str(python), str(Path(__file__).with_name("mapanything_runner.py")),
                                  str(tmp / "job.json"), str(model)],
                                 cwd=self.folder, capture_output=True, text=True, timeout=3600)
            if run.returncode:
                raise RuntimeError("MapAnything failed: " + run.stderr.strip()[-400:])
            for i, f in enumerate(frames):
                with np.load(tmp / f"{i:05d}.npz") as z:
                    yield i, _enlarge(z["depth"], z["K"], f["K"], f["size"])


def _enlarge(depth, k, K, size):
    """The model works on a small, slightly cropped picture. 0 where it saw nothing."""
    h, w = size
    u = (np.arange(w) - K[0, 2]) / K[0, 0] * k[0, 0] + k[0, 2]
    v = (np.arange(h) - K[1, 2]) / K[1, 1] * k[1, 1] + k[1, 2]
    uu, vv = np.meshgrid(u.astype(np.float32), v.astype(np.float32))
    near = cv2.remap(depth.astype(np.float32), uu, vv, cv2.INTER_NEAREST, borderValue=0)
    smooth = cv2.remap(depth.astype(np.float32), uu, vv, cv2.INTER_LINEAR, borderValue=0)
    # Never blend across an edge or into a masked pixel
    return np.where(np.abs(smooth - near) < 0.03 * near, smooth, near)


def create(name: str = config.DEPTH_MODEL):
    return MapAnythingEstimator() if name == "mapanything" else DepthPro2Estimator(name)
