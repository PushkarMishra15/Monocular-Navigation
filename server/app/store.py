"""Everything about one mapped site, on disk under DATA_DIR/<site>/."""
import json
import re
import shutil
import threading

import cv2
import numpy as np

from . import config, geometry as g

_lock = threading.RLock()


class Site:
    def __init__(self, name: str):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name):
            raise ValueError("Site name: 1-40 letters, digits, _ or -")
        self.name = name
        self.dir = config.DATA_DIR / name

    # ---- small JSON files
    def read(self, name, default):
        p = self.dir / f"{name}.json"
        with _lock:
            return json.loads(p.read_text()) if p.exists() else default

    def write(self, name, value):
        with _lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.dir / f"{name}.tmp"
            tmp.write_text(json.dumps(value))
            tmp.replace(self.dir / f"{name}.json")

    def exists(self):
        return self.dir.exists()

    def reset(self):
        with _lock:
            if self.dir.exists():
                shutil.rmtree(self.dir)
            (self.dir / "frames").mkdir(parents=True)

    # ---- keyframes
    def add_keyframe(self, jpeg: bytes, cam: dict) -> int:
        with _lock:
            frames = self.read("frames", [])
            i = len(frames)
            (self.dir / "frames").mkdir(parents=True, exist_ok=True)
            (self.dir / "frames" / f"{i:05d}.jpg").write_bytes(jpeg)
            frames.append(cam)
            self.write("frames", frames)
            return i + 1

    def load_upright(self, i: int, cam: dict):
        """(bgr, K, R_wc, C) with the picture turned so that up is up."""
        img = cv2.imread(str(self.dir / "frames" / f"{i:05d}.jpg"), cv2.IMREAD_COLOR)
        return upright(img, cam)


def upright(img, cam):
    if img is None:
        raise ValueError("Not a readable image")
    h, w = img.shape[:2]
    sx, sy = w / cam["width"], h / cam["height"]
    K = np.array([[cam["fx"] * sx, 0, cam["cx"] * sx], [0, cam["fy"] * sy, cam["cy"] * sy], [0, 0, 1.0]])
    R, C = g.pose_from_phone(cam["t"], cam["q"])
    k = g.upright_turns(R)
    K, R, _ = g.rotate_camera(K, R, (w, h), k)
    return np.ascontiguousarray(np.rot90(img, k)), K, R, C
