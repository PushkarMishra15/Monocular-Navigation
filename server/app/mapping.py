"""Offline step: keyframes + ARCore poses + depth model -> walkable grid + feature map."""
import logging

import cv2
import numpy as np

from . import align, config, features, geometry as g, reconstruct

FREE, BLOCKED, UNKNOWN = 0, 1, 2


def _project_matrix(K, R, C):
    return K @ np.hstack([R.T, (-R.T @ C)[:, None]])


def triangulate(a, b):
    """Points of frame a seen in frame b -> (index in a, z in a, world xyz), metric via ARCore."""
    baseline = np.linalg.norm(a["C"] - b["C"])
    none = np.zeros(0, int), np.zeros(0), np.zeros((0, 3))
    if not 0.08 < baseline < 2.5 or a["R"][:, 2] @ b["R"][:, 2] < 0.6:
        return none
    m = features.match(a["desc"], b["desc"])
    if len(m) < 12:
        return none
    pa, pb = a["pts"][m[:, 0]], b["pts"][m[:, 1]]
    Pa, Pb = _project_matrix(a["K"], a["R"], a["C"]), _project_matrix(b["K"], b["R"], b["C"])
    X = cv2.triangulatePoints(Pa, Pb, pa.T.astype(float), pb.T.astype(float))
    X = (X[:3] / np.where(np.abs(X[3]) < 1e-12, 1e-12, X[3])).T
    ok = np.isfinite(X).all(1)
    for P, p in ((Pa, pa), (Pb, pb)):
        q = X @ P[:, :3].T + P[:, 3]
        ok &= (q[:, 2] > 0.1) & (np.linalg.norm(q[:, :2] / np.maximum(q[:, 2:], 1e-6) - p, axis=1) < 3)
    ra, rb = X - a["C"], X - b["C"]
    cosang = (ra * rb).sum(1) / (np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1) + 1e-9)
    ok &= cosang < np.cos(np.radians(2.0))  # enough parallax to trust the depth
    z = (X - a["C"]) @ a["R"][:, 2]
    return m[ok, 0], z[ok], X[ok]


def _sample(depth, pts):
    h, w = depth.shape
    u = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    v = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return depth[v, u]


def _clean(depth):
    """Drop far, invalid and 'flying' pixels at object edges."""
    d = np.where(np.isfinite(depth), depth, 1e3).astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    jump = cv2.dilate(d, kernel) - cv2.erode(d, kernel)
    # Floors seen at a grazing angle change quickly too, hence the generous limit.
    return np.where((d > config.DEPTH_MIN_M) & (d < config.DEPTH_MAX_M) & (jump < 0.08 * d), d, 0)


def _cloud(depth, K, R, C, step=3):
    v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    z = depth[v, u].ravel()
    ok = z > 0
    u, v, z = u.ravel()[ok], v.ravel()[ok], z[ok]
    P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    return P @ R.T + C


def build(site, estimator, progress=lambda text, frac: None, reuse_depth=False):
    cams = site.read("frames", [])
    if len(cams) < 5:
        raise RuntimeError("Need at least 5 keyframes; walk the route with mapping switched on")

    frames = []
    for i, cam in enumerate(cams):
        progress("Finding features", 0.2 * i / len(cams))
        img, K, R, C = site.load_upright(i, cam)
        pts, desc = features.extract(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        frames.append(dict(K=K, R=R, C=C, pts=pts, desc=desc, size=img.shape[:2]))

    # Depth
    (site.dir / "depth").mkdir(exist_ok=True)
    piece = align.split(frames)
    depth_model = _depth(site, estimator, cams, frames, piece, progress, reuse_depth)

    # First pass inside each piece of the walk, then put the pieces together, then a second pass.
    if max(piece):
        progress("Repairing tracking jumps", 0.7)
        tri, scales = _motion_scale(site, frames, piece)
        moves, piece = align.solve(frames, _feature_points(site, frames, tri, scales))
    else:
        moves = [(0.0, np.zeros(3))] * len(frames)
    lost = [i for i, m in enumerate(moves) if m is None]
    for f, m in zip(frames, moves):
        if m is not None:
            f["R"], f["C"] = g.R_yaw(m[0]) @ f["R"], g.R_yaw(m[0]) @ f["C"] + m[1]
    # Frames that fit nowhere keep a number of their own, so nothing is triangulated with them
    group = [-1 - i if m is None else 0 for i, m in enumerate(moves)]
    progress("Triangulating", 0.75)
    tri, scales = _motion_scale(site, frames, group)
    for i in lost:
        scales[i] = np.nan
    if np.isfinite(scales).sum() < 3:
        raise RuntimeError("Too little texture or movement to fix the scale; walk slower with more light")
    _move_destinations(site, cams, moves)

    # Then use the floor: once its height is known, any frame that shows it gets its scale from it.
    levels = [_flat_levels(np.load(site.dir / "depth" / f"{i:05d}.npy").astype(np.float32), a["K"], a["R"])
              for i, a in enumerate(frames)]
    floor = _floor_height(frames, levels, scales)
    typical, from_motion = np.nanmedian(scales), int(np.isfinite(scales).sum())
    for i, a in enumerate(frames):
        if np.isfinite(scales[i]) or not len(levels[i]) or i in lost:
            continue
        # The lowest large flat surface in this picture is the floor, if the scale it implies is sane
        s = (floor - a["C"][1]) / _lowest_peak(levels[i])
        if abs(np.log(max(s, 1e-3) / typical)) < 0.35:
            scales[i] = s
    # Frames that still have no scale are left out: a hole is better than a wall in the wrong place.
    use = [i for i in range(len(frames)) if np.isfinite(scales[i])]

    progress("Building the walkable grid", 0.82)
    clouds, all_pts, all_desc, all_frame = [], [], [], []
    for i in use:
        a = frames[i]
        d = _clean(np.load(site.dir / "depth" / f"{i:05d}.npy").astype(np.float32) * scales[i])
        clouds.append(_cloud(d, a["K"], a["R"], a["C"]))
        # 3D position of every feature: triangulated where possible, else from depth
        z = _sample(d, a["pts"])
        rays = np.column_stack([(a["pts"] - a["K"][[0, 1], 2]) / a["K"][[0, 1], [0, 1]], np.ones(len(z))])
        X = (rays * z[:, None]) @ a["R"].T + a["C"]
        ok = z > 0
        idx, _, Xt = tri[i]
        X[idx], ok[idx] = Xt, True
        all_pts.append(X[ok]); all_desc.append(a["desc"][ok]); all_frame.append(np.full(ok.sum(), i))

    grid = _grid(clouds, np.array([frames[i]["C"] for i in range(len(frames)) if i not in lost]), floor)
    np.savez(site.dir / "grid.npz", **grid)
    np.savez(site.dir / "features.npz", pts=np.concatenate(all_pts).astype(np.float32),
             desc=np.concatenate(all_desc).astype(np.float16), frame=np.concatenate(all_frame).astype(np.int32),
             centers=np.array([f["C"] for f in frames]))
    # The mesh is only for looking at; navigation must not depend on it.
    try:
        triangles = reconstruct.reconstruct(site, cams, frames, scales, use, _clean, float(grid["floor_y"]),
                                            lambda f: progress("Building the 3D model", 0.85 + 0.14 * f))
    except Exception as e:
        logging.getLogger("nav").exception("3D model failed")
        triangles = f"failed: {e}"
    return dict(depth_model=depth_model, triangles=triangles, keyframes=len(frames), depth_scale=round(float(typical), 3), floor_y=float(grid["floor_y"]),
                scaled_frames=from_motion, used_frames=len(use),
                tracking_jumps=int(max(piece)), unplaced_frames=lost,
                skipped_frames=[i for i in range(len(frames)) if i not in use])


def _depth(site, estimator, cams, frames, piece, progress, reuse):
    """Fills depth/<i>.npy (raw model output) and returns the name of the model that made it."""
    folder = site.dir / "depth"
    note = folder / "model.txt"
    made_by = note.read_text() if note.exists() else "depthpro2-s"  # maps from before the note existed
    name = made_by if estimator is None else getattr(estimator, "name", type(estimator).__name__)
    saved = [folder / f"{i:05d}.npy" for i in range(len(frames))]
    reuse = reuse and made_by == name  # never mix two models in one map
    missing = [i for i, p in enumerate(saved) if not (reuse and p.exists())]
    if not missing:
        return name
    if not reuse:
        note.unlink(missing_ok=True)
    if hasattr(estimator, "infer_all"):
        progress(f"Running {name}", 0.2)
        pictures = (site.load_upright(i, c)[0] for i, c in enumerate(cams))
        for i, d in estimator.infer_all(pictures, frames, piece):
            np.save(saved[i], d.astype(np.float16))
    else:
        for i in missing:
            progress(f"Running {name}", 0.2 + 0.5 * i / len(frames))
            img, *_ = site.load_upright(i, cams[i])
            d = estimator.infer(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), float(frames[i]["K"][0, 0]), str(i))
            np.save(saved[i], d.astype(np.float16))
    note.write_text(name)
    return name


def _motion_scale(site, frames, group):
    """Triangulated points and depth scale of each frame, from ARCore motion inside its group."""
    tri, scales = [], np.full(len(frames), np.nan)
    for i, a in enumerate(frames):
        parts = [triangulate(a, frames[j]) for j in _partners(frames, i) if group[j] == group[i]]
        tri.append([np.concatenate(x) for x in zip(*parts)] if parts
                   else [np.zeros(0, int), np.zeros(0), np.zeros((0, 3))])
        d = np.load(site.dir / "depth" / f"{i:05d}.npy")
        idx, z, _ = tri[i]
        near = z < 2 * config.DEPTH_MAX_M
        r = z[near] / np.maximum(_sample(d, a["pts"][idx[near]]), 1e-3)
        r = r[np.isfinite(r)]
        if len(r) >= 20:
            lo, mid, hi = np.percentile(r, [25, 50, 75])
            if hi / lo < 1.3:  # the points agree with each other
                scales[i] = mid
    return tri, scales


def _feature_points(site, frames, tri, scales):
    """3D point of every feature (nan where unknown), good enough to line pieces up."""
    typical = np.nanmedian(scales) if np.isfinite(scales).any() else 1.0
    out = []
    for i, a in enumerate(frames):
        s = scales[i] if np.isfinite(scales[i]) else typical
        d = _clean(np.load(site.dir / "depth" / f"{i:05d}.npy").astype(np.float32) * s)
        z = _sample(d, a["pts"])
        rays = np.column_stack([(a["pts"] - a["K"][[0, 1], 2]) / a["K"][[0, 1], [0, 1]], np.ones(len(z))])
        X = (rays * z[:, None]) @ a["R"].T + a["C"]
        X[z <= 0] = np.nan
        X[tri[i][0]] = tri[i][2]
        out.append(X)
    return out


def _move_destinations(site, cams, moves):
    """Saved places move with the piece of the walk in which they were saved."""
    places = site.read("destinations", [])
    at = np.array([[c["t"][0], c["t"][2]] for c in cams])
    for p in places:
        i = int(np.linalg.norm(at - [p["x"], p["z"]], axis=1).argmin())
        p.pop("map_x", None), p.pop("map_z", None)
        p["lost"] = moves[i] is None
        if moves[i] is not None:
            x, _, z = g.R_yaw(moves[i][0]) @ [p["x"], cams[i]["t"][1], p["z"]] + moves[i][1]
            p["map_x"], p["map_z"] = float(x), float(z)
    site.write("destinations", places)


def _partners(frames, i, most=10):
    """Frames likely to see the same things as frame i: neighbours in time, then in space."""
    a = frames[i]
    near = [j for j in range(max(0, i - 2), min(len(frames), i + 3)) if j != i]
    rest = [j for j in range(len(frames)) if j not in near and j != i and
            0.08 < np.linalg.norm(frames[j]["C"] - a["C"]) < 2.5 and frames[j]["R"][:, 2] @ a["R"][:, 2] > 0.75]
    rest.sort(key=lambda j: np.linalg.norm(frames[j]["C"] - a["C"]))
    return near + rest[:most - len(near)]


def _flat_levels(depth, K, R, step=6):
    """Unscaled heights, relative to the camera, of pixels on level surfaces below it."""
    d = cv2.blur(np.where(np.isfinite(depth), depth, 0), (step, step))[::step, ::step]
    v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]] * step
    P = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1) @ R.T
    n = np.cross(P[2:, 1:-1] - P[:-2, 1:-1], P[1:-1, 2:] - P[1:-1, :-2])
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    mid = P[1:-1, 1:-1]
    y = mid[..., 1][(n[..., 1] > 0.94) & (mid[..., 1] < -0.3) & (d[1:-1, 1:-1] < 8)]
    return y if len(y) > 0.03 * d.size else y[:0]


def _lowest_peak(y, bin_m=0.04, share=0.3):
    """Height of the lowest level that holds a good share of the points."""
    hist, edges = np.histogram(y, bins=np.arange(y.min() - 0.1, y.max() + 0.15, bin_m))
    smooth = np.convolve(hist, np.ones(3), "same")
    k = np.nonzero(smooth >= share * smooth.max())[0][0]
    k = k + int(smooth[k:k + 4].argmax())
    centre = (edges[k] + edges[k + 1]) / 2
    return float(np.median(y[np.abs(y - centre) < 1.5 * bin_m]))


def _floor_height(frames, levels, scales):
    good = [i for i in range(len(frames)) if np.isfinite(scales[i]) and len(levels[i])]
    if not good:
        raise RuntimeError("The floor is not visible; tilt the phone slightly downwards while mapping")
    # Every frame counts equally, so a long stop at a table does not outvote the floor
    rng = np.random.default_rng(0)
    y = np.concatenate([frames[i]["C"][1] + scales[i] * rng.choice(levels[i], 1000) for i in good])
    floor = _lowest_peak(y)
    height = np.percentile([f["C"][1] for f in frames], 75) - floor
    if not 0.8 < height < 2.2:
        raise RuntimeError(f"The floor seems to be {height:.1f} m below the phone, which cannot be right. "
                           "Hold the phone at chest height, tilted slightly down, and map again")
    return floor


def _grid(clouds, centers, floor):
    P = np.concatenate(clouds)
    cell = config.CELL_M
    lo = np.floor(np.minimum(np.percentile(P[:, [0, 2]], 0.5, 0), centers[:, [0, 2]].min(0)) / cell - 5) * cell
    hi = np.maximum(np.percentile(P[:, [0, 2]], 99.5, 0), centers[:, [0, 2]].max(0)) + 5 * cell
    nx, nz = np.ceil((hi - lo) / cell).astype(int)
    if nx * nz > 25_000_000:
        raise RuntimeError("Map is unreasonably large; tracking probably jumped while mapping")

    votes_free, votes_block = np.zeros((nz, nx), np.int32), np.zeros((nz, nx), np.int32)
    for pts in clouds:
        ij = np.floor((pts[:, [0, 2]] - lo) / cell).astype(int)
        ok = (ij >= 0).all(1) & (ij[:, 0] < nx) & (ij[:, 1] < nz)
        flat, h = ij[ok, 1] * nx + ij[ok, 0], pts[ok, 1] - floor
        on_floor = np.bincount(flat[np.abs(h) <= config.STEP_M], minlength=nx * nz)
        # Obstacles, and drops such as stairs going down
        solid = np.bincount(flat[((h > config.STEP_M) & (h < config.HEAD_M)) | (h < -0.25)], minlength=nx * nz)
        # One vote per frame, so a single long look at something does not dominate
        votes_free += ((on_floor >= 2) & (solid < 2)).reshape(nz, nx)
        votes_block += (solid >= 2).reshape(nz, nx)

    state = np.full((nz, nx), UNKNOWN, np.uint8)
    state[votes_free >= 1] = FREE
    state[(votes_block >= 2) & (votes_block >= 0.35 * votes_free)] = BLOCKED

    # Wherever the mapper walked is certainly walkable.
    walked = np.zeros((nz, nx), np.uint8)
    p = np.floor((centers[:, [0, 2]] - lo) / cell).astype(int)
    for a, b in zip(p[:-1], p[1:]):
        if np.linalg.norm(a - b) * cell < 1.5:
            cv2.line(walked, tuple(map(int, a)), tuple(map(int, b)), 1, max(1, int(round(0.3 / cell))))
    state[walked > 0] = FREE
    return dict(state=state, walked=walked, origin=lo, cell=cell, floor_y=floor)
