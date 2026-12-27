"""SIFT features (patent-free, runs on a CPU)."""
import cv2
import numpy as np

_MAX = 3000


def extract(gray: np.ndarray):
    kps, desc = cv2.SIFT_create(nfeatures=_MAX, contrastThreshold=0.02).detectAndCompute(gray, None)
    if desc is None or len(kps) < 2:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    desc = np.sqrt(desc / (desc.sum(1, keepdims=True) + 1e-7)).astype(np.float32)  # RootSIFT
    return np.float32([k.pt for k in kps]), desc


def match(d1, d2, ratio=0.8) -> np.ndarray:
    """Mutual nearest neighbours that pass the ratio test, as index pairs (N, 2)."""
    if len(d1) < 2 or len(d2) < 2:
        return np.zeros((0, 2), int)
    sim = d1 @ d2.T
    top = np.argpartition(-sim, 1, axis=1)[:, :2]
    r = np.arange(len(d1))
    s = sim[r[:, None], top]
    swap = s[:, 0] < s[:, 1]
    top[swap], s[swap] = top[swap][:, ::-1], s[swap][:, ::-1]
    dist = np.sqrt(np.maximum(2 - 2 * s, 0))
    ok = (dist[:, 0] < ratio * dist[:, 1]) & (sim.argmax(0)[top[:, 0]] == r)
    return np.stack([r[ok], top[ok, 0]], 1)
