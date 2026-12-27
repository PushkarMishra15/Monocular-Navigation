"""A textured 8 x 5 m room, split by a wall with a gap, rendered by ray casting."""
import cv2
import numpy as np

W, H, F = 640, 480, 480.0
WALL_X, GAP_Z = 4.0, 3.4  # wall at x = 4 from z = 0 to z = 3.4; the way through is z > 3.4


class World:
    def __init__(self, seed=1):
        rng = np.random.default_rng(seed)
        # axis, value, (lo, hi) on the two other axes
        self.rects = [
            (1, 0.0, (0, 8), (0, 5)), (1, 2.6, (0, 8), (0, 5)),
            (0, 0.0, (0, 2.6), (0, 5)), (0, 8.0, (0, 2.6), (0, 5)),
            (2, 0.0, (0, 8), (0, 2.6)), (2, 5.0, (0, 8), (0, 2.6)),
            (0, WALL_X - .05, (0, 2.6), (0, GAP_Z)), (0, WALL_X + .05, (0, 2.6), (0, GAP_Z)),
            (2, GAP_Z, (WALL_X - .05, WALL_X + .05), (0, 2.6)),
        ]
        self.tex = []
        for _ in self.rects:
            t = np.zeros((1024, 1024), np.float32)
            for s in (16, 48, 128, 256):
                t += cv2.resize(rng.random((s, s), np.float32), (1024, 1024), interpolation=cv2.INTER_CUBIC)
            t = cv2.normalize(t, None, 20, 235, cv2.NORM_MINMAX)
            self.tex.append(t)

    def render(self, R, C, w=W, h=H, f=F):
        """OpenCV-convention camera -> (grey image, z depth)."""
        v, u = np.mgrid[0:h, 0:w]
        d = np.stack([(u - (w - 1) / 2) / f, (v - (h - 1) / 2) / f, np.ones_like(u, float)], -1) @ R.T
        best, img = np.full((h, w), np.inf), np.zeros((h, w), np.float32)
        for (ax, val, r1, r2), tex in zip(self.rects, self.tex):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (val - C[ax]) / d[..., ax]
            o1, o2 = [i for i in range(3) if i != ax]
            p1, p2 = C[o1] + t * d[..., o1], C[o2] + t * d[..., o2]
            hit = (t > .01) & (t < best) & (p1 >= r1[0]) & (p1 <= r1[1]) & (p2 >= r2[0]) & (p2 <= r2[1])
            mx, my = np.where(hit, p1 * 125, 0).astype(np.float32), np.where(hit, p2 * 125, 0).astype(np.float32)
            img = np.where(hit, cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP), img)
            best = np.where(hit, t, best)
        return np.clip(img, 0, 255).astype(np.uint8), best


def camera(yaw, pitch_down=0.25, roll=0.0):
    """OpenCV rotation. yaw 0 looks along +x, pi/2 along +z."""
    fwd = np.array([np.cos(yaw) * np.cos(pitch_down), -np.sin(pitch_down), np.sin(yaw) * np.cos(pitch_down)])
    right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(fwd, right), fwd], 1)
    c, s = np.cos(roll), np.sin(roll)
    return R @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def quat(R):
    w = np.sqrt(max(0, 1 + np.trace(R))) / 2
    if w > 1e-3:
        return [(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w]
    vals, vecs = np.linalg.eigh(np.array(R) + np.array(R).T)
    return [*vecs[:, -1], 0.0]


def phone_camera(R_cv, C, w=W, h=H, f=F):
    return dict(fx=f, fy=f, cx=(w - 1) / 2, cy=(h - 1) / 2, width=w, height=h,
                t=[float(x) for x in C], q=[float(x) for x in quat(R_cv @ np.diag([1., -1, -1]))])
