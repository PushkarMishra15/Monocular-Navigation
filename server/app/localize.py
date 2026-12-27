"""Where is this picture in the map? Returns the transform phone-session frame -> map frame."""
import cv2
import numpy as np

from . import config, features, geometry as g
from .store import upright

SEARCH_PX = 20.0      # first search: one degree of error in "up" moves a point about 25 px
UP_SIGMA_DEG = 1.0    # how well ARCore knows "up"
PIXEL_SIGMA = 3.0
MAX_APART_M = 0.5     # two answers further apart than this: we do not know where we are


class FeatureMap:
    def __init__(self, npz):
        self.pts, self.desc, self.frame = npz["pts"], npz["desc"].astype(np.float32), npz["frame"]
        self.n = len(npz["centers"])
        self.index = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
        self.index.add([self.desc])
        self.index.train()

    def candidates(self, desc, top=6):
        votes = np.zeros(self.n)
        for m in self.index.knnMatch(desc, k=3):
            for f in {int(self.frame[x.trainIdx]) for x in m}:
                votes[f] += 1
        return np.argsort(-votes)[:top]


def fail(reason, **kw):
    return dict(ok=False, reason=reason, **kw)


def _hypotheses(p3, rays, rng, n):
    """Poses that fit two random matches exactly, given "up". Returns R_yaw (H, 3, 3) and C (H, 3).

    With R = R_yaw(a), c = cos a, s = sin a and D = R^T C, a point X on ray r satisfies
    r x (R^T X - D) = 0, which is linear in (c, s, D). Two points leave one free direction,
    and c^2 + s^2 = 1 picks at most two solutions on it.
    """
    pick = rng.integers(0, len(p3), (n, 2))
    pick = pick[pick[:, 0] != pick[:, 1]]
    X, r = p3[pick], rays[pick]
    zero = np.zeros(X.shape[:2])
    cross = np.stack([np.stack([zero, -r[..., 2], r[..., 1]], -1),
                      np.stack([r[..., 2], zero, -r[..., 0]], -1),
                      np.stack([-r[..., 1], r[..., 0], zero], -1)], -2)
    # R^T X = c * (x, 0, z) + s * (-z, 0, x) + (0, y, 0)
    M = np.stack([np.stack([X[..., 0], zero, X[..., 2]], -1), np.stack([-X[..., 2], zero, X[..., 0]], -1)], -1)
    A = np.concatenate([cross @ M, -cross], -1).reshape(len(X), 6, 5)
    b = -(cross @ np.stack([zero, X[..., 1], zero], -1)[..., None]).reshape(len(X), 6)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    ok = S[:, 3] > 1e-6 * S[:, 0]
    U, S, Vt, b = U[ok], S[ok], Vt[ok], b[ok]
    base = np.einsum("nk,nkj->nj", np.einsum("nik,ni->nk", U[:, :, :4], b) / S[:, :4], Vt[:, :4])
    free = Vt[:, 4]
    qa, qb = (free[:, :2] ** 2).sum(1), (free[:, :2] * base[:, :2]).sum(1)
    disc = qb ** 2 - qa * ((base[:, :2] ** 2).sum(1) - 1)
    ok = (disc >= 0) & (qa > 1e-12)
    base, free, qa, qb, root = base[ok], free[ok], qa[ok], qb[ok], np.sqrt(disc[ok])
    v = np.concatenate([base + ((-qb + k * root) / qa)[:, None] * free for k in (1, -1)])
    c, s, o, i = v[:, 0], v[:, 1], np.zeros(len(v)), np.ones(len(v))
    R = np.stack([np.stack([c, o, s], -1), np.stack([o, i, o], -1), np.stack([-s, o, c], -1)], -2)
    return R, np.einsum("nij,nj->ni", R, v[:, 2:])


def _errors(p3, p2, K, R, C):
    """Pixel error of every point for camera (R map<-camera, C). Points behind it are infinitely wrong."""
    q = (p3 - C) @ R
    z = np.where(q[:, 2] > 0.05, q[:, 2], np.nan)
    e = np.hypot(K[0, 0] * q[:, 0] / z + K[0, 2] - p2[:, 0], K[1, 1] * q[:, 1] / z + K[1, 2] - p2[:, 1])
    return np.nan_to_num(e, nan=np.inf)


def _refine(p3, p2, K, R, C, R_sc):
    """Least squares over the full pose, where leaning away from ARCore's "up" has a cost."""
    f = np.array([K[0, 0], K[1, 1]])
    for _ in range(10):
        q = (p3 - C) @ R
        if (q[:, 2] < 0.05).any():
            return None
        res = q[:, :2] / q[:, 2:] * f + K[[0, 1], 2] - p2
        P = np.zeros((len(q), 2, 3))
        P[:, 0, 0], P[:, 1, 1] = f[0] / q[:, 2], f[1] / q[:, 2]
        P[:, :, 2] = -q[:, :2] * f / q[:, 2:] ** 2
        # R <- exp(w) R and C <- C + d, both in map axes
        d = p3 - C
        zero = np.zeros(len(d))
        skew = np.stack([np.stack([zero, -d[:, 2], d[:, 1]], -1), np.stack([d[:, 2], zero, -d[:, 0]], -1),
                         np.stack([-d[:, 1], d[:, 0], zero], -1)], -2)
        J = np.concatenate([P @ (R.T @ skew), P @ -R.T], -1).reshape(-1, 6) / PIXEL_SIGMA
        r = res.ravel() / PIXEL_SIGMA
        w = 1 / np.sqrt(1 + np.repeat((res ** 2).sum(1), 2) / 9)  # distant points count less
        up = (R @ R_sc.T)[:, 1]  # where ARCore's up points in the map; should be (0, 1, 0)
        G = np.zeros((2, 6))
        G[0, 2], G[1, 0] = -up[1], up[1]
        lean = np.array([up[0], up[2]])
        k = 1 / np.radians(UP_SIGMA_DEG)
        H = J.T @ (J * w[:, None]) + k * k * G.T @ G
        step = -np.linalg.solve(H + 1e-9 * np.eye(6), J.T @ (r * w) + k * k * G.T @ lean)
        R, C = cv2.Rodrigues(step[:3])[0] @ R, C + step[3:]
        if np.abs(step).max() < 1e-6:
            break
    return R, C


def solve_pose(p3, p2, K, R_sc):
    """(rvec, tvec, inlier indices) or None.

    ARCore knows which way is up to about a degree. When the matches lie on one small flat patch,
    a free solution can lean 10 degrees or more and put the camera in the wrong place, so the search
    turns only about "up", and the refinement may lean only as far as the matches really demand.
    """
    limit = config.MAX_REPROJ_PX * 1.5
    if len(p3) < 6:
        return None
    rays = np.column_stack([(p2 - K[[0, 1], 2]) / K[[0, 1], [0, 1]], np.ones(len(p2))]) @ R_sc.T
    rng = np.random.default_rng(0)
    Rs, Cs = _hypotheses(p3, rays, rng, 1500)
    if not len(Rs):
        return None
    # Score on part of the matches, with room for a small error in "up"
    some = rng.permutation(len(p3))[:400]
    q = np.einsum("nij,nkj->nki", (Rs @ R_sc).transpose(0, 2, 1), p3[some][None] - Cs[:, None])
    z = np.where(q[..., 2] > 0.05, q[..., 2], np.nan)
    e2 = (K[0, 0] * q[..., 0] / z + K[0, 2] - p2[some, 0]) ** 2 + (K[1, 1] * q[..., 1] / z + K[1, 2] - p2[some, 1]) ** 2
    score = np.maximum(0, 1 - np.nan_to_num(e2, nan=np.inf) / (SEARCH_PX ** 2)).sum(1)
    best = None
    for h in np.argsort(-score)[:5]:
        R, C = Rs[h] @ R_sc, Cs[h]
        for px in (SEARCH_PX, 2 * limit, limit, limit):
            near = _errors(p3, p2, K, R, C) < px
            if near.sum() < 6:
                break
            pose = _refine(p3[near], p2[near], K, R, C, R_sc)
            if pose is None:
                break
            R, C = pose
        else:
            inl = np.nonzero(_errors(p3, p2, K, R, C) < limit)[0]
            if len(inl) >= 6 and (best is None or len(inl) > len(best[2])):
                best = R, C, inl
    if best is None:
        return None
    R, C, inl = best
    return cv2.Rodrigues(R.T)[0], (-R.T @ C)[:, None], inl


def free_lean(p3, p2, K, R_sc, inliers):
    """Lean in degrees of the pose found without using "up", or 0 if there is no strong one.

    solve_pose() trusts ARCore's "up", so it cannot notice when that is wrong. This can.
    """
    try:
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            p3, p2, K, None, iterationsCount=2000, reprojectionError=config.MAX_REPROJ_PX * 1.5,
            confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    except cv2.error:
        return 0.0
    if not ok or inl is None or len(inl) < max(6, inliers / 2):
        return 0.0
    inl = inl.ravel()
    rvec, _ = cv2.solvePnPRefineLM(p3[inl], p2[inl], K, None, rvec, tvec)
    return g.tilt_deg(cv2.Rodrigues(rvec)[0].T @ R_sc.T)


def other_place(p3, p2, K, R_sc, rvec, tvec):
    """Metres to a second place that the remaining matches support just as validly, or 0.

    A door that stood at two angles during the scan, or two equal objects, give two answers.
    """
    e = np.linalg.norm(cv2.projectPoints(p3, rvec, tvec, K, None)[0][:, 0] - p2, axis=1)
    rest = ~(e < config.MAX_REPROJ_PX * 1.5)
    pose = solve_pose(p3[rest], p2[rest], K, R_sc)
    if pose is None or len(np.unique(p2[rest][pose[2]], axis=0)) < config.MIN_INLIERS:
        return 0.0
    here, there = (-cv2.Rodrigues(r)[0].T @ t.ravel() for r, t in ((rvec, tvec), pose[:2]))
    return float(np.linalg.norm(here - there))


def localize(fmap: FeatureMap, img, cam):
    img, K, R_sc, C_s = upright(img, cam)  # R_sc, C_s: camera in the phone's session frame
    pts, desc = features.extract(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if len(pts) < 50:
        return fail("too_few_features")

    p2, p3, seen = [], [], set()
    for f in fmap.candidates(desc):
        sel = np.nonzero(fmap.frame == f)[0]
        for q, m in features.match(desc, fmap.desc[sel]):
            p2.append(pts[q]); p3.append(fmap.pts[sel[m]]); seen.add(int(q))
    if len(seen) < config.MIN_INLIERS:
        return fail("too_few_matches", matches=len(seen))

    p2, p3 = np.float64(p2), np.float64(p3)
    pose = solve_pose(p3, p2, K, R_sc)
    if pose is None:
        return fail("no_pose")
    rvec, tvec, inl = pose
    unique = len({tuple(p) for p in p2[inl]})
    err = float(np.median(np.linalg.norm(
        cv2.projectPoints(p3[inl], rvec, tvec, K, None)[0][:, 0] - p2[inl], axis=1)))
    if unique < config.MIN_INLIERS or err > config.MAX_REPROJ_PX:
        return fail("weak_match", inliers=unique, reproj_px=round(err, 2))

    R_mc = cv2.Rodrigues(rvec)[0].T
    C_m = -R_mc @ tvec.ravel()
    R_ms = R_mc @ R_sc.T
    # Both frames are gravity aligned, so a true match can only differ by a turn about "up".
    lean, free = g.tilt_deg(R_ms), free_lean(p3, p2, K, R_sc, len(inl))
    tilt = max(lean, free)
    if lean > 3 * UP_SIGMA_DEG or tilt > config.MAX_TILT_DEG:
        return fail("gravity_mismatch", inliers=unique, tilt_deg=round(tilt, 1))
    apart = other_place(p3, p2, K, R_sc, rvec, tvec)
    if apart > MAX_APART_M:
        return fail("two_places", inliers=unique, apart_m=round(apart, 2))
    yaw = g.yaw_of(R_ms)
    t = C_m - g.R_yaw(yaw) @ C_s
    return dict(ok=True, reason="", yaw=yaw, t=[float(v) for v in t], inliers=unique,
                reproj_px=round(err, 2), tilt_deg=round(tilt, 2), position=[float(v) for v in C_m])
