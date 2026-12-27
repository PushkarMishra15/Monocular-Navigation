"""Coloured 3D mesh: every depth map is fused into one TSDF volume, then meshed."""

import numpy as np

MAX_DEPTH_M = 5.0
MAX_VOXELS = 14_000_000


def fuse(frames, load, floor_y, centers, voxel=0.03, progress=lambda f: None):
    """frames: dicts with K, R, C. load(i) -> (bgr, metric depth with 0 = invalid)."""
    lo = np.array([centers[:, 0].min() - 3.5, floor_y - 0.3, centers[:, 2].min() - 3.5])
    hi = np.array([centers[:, 0].max() + 3.5, floor_y + 3.2, centers[:, 2].max() + 3.5])
    voxel = max(voxel, float((np.prod(hi - lo) / MAX_VOXELS) ** (1 / 3)))
    n = np.ceil((hi - lo) / voxel).astype(int)
    trunc = 4 * voxel
    tsdf = np.ones(n, np.float32)
    weight = np.zeros(n, np.float32)
    color = np.zeros((*n, 3), np.float32)

    for i, f in enumerate(frames):
        progress(i / len(frames))
        bgr, depth = load(i)
        K, R, C = f["K"], f["R"], f["C"]
        h, w = depth.shape
        # Only voxels inside the box around this camera's view
        px = np.array([[0, 0], [w, 0], [0, h], [w, h]], float)
        rays = np.column_stack([(px - K[[0, 1], 2]) / K[[0, 1], [0, 1]], np.ones(4)]) * MAX_DEPTH_M
        box = np.vstack([rays @ R.T + C, C])
        a = np.clip(np.floor((box.min(0) - lo) / voxel).astype(int), 0, n)
        b = np.clip(np.ceil((box.max(0) - lo) / voxel).astype(int) + 1, 0, n)
        if (b <= a).any():
            continue
        s = tuple(slice(p, q) for p, q in zip(a, b))
        ax = [(lo[k] + (np.arange(a[k], b[k]) + 0.5) * voxel - C[k]).astype(np.float32) for k in range(3)]
        x, y, z = (ax[0][:, None, None] * R[0, k] + ax[1][None, :, None] * R[1, k]
                   + ax[2][None, None, :] * R[2, k] for k in range(3))
        ok = (z > 0.2) & (z < MAX_DEPTH_M + trunc)
        idx = np.nonzero(ok)
        z = z[idx]
        u = np.round(x[idx] / z * K[0, 0] + K[0, 2]).astype(np.int32)
        v = np.round(y[idx] / z * K[1, 1] + K[1, 2]).astype(np.int32)
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx, z, u, v = tuple(q[inside] for q in idx), z[inside], u[inside], v[inside]
        d = depth[v, u]
        sdf = d - z
        good = (d > 0) & (d < MAX_DEPTH_M) & (sdf > -trunc)
        idx, z, u, v, sdf = tuple(q[good] for q in idx), z[good], u[good], v[good], sdf[good]
        new = np.minimum(sdf / trunc, 1).astype(np.float32)
        wn = (1 / (0.5 + z * z)).astype(np.float32)  # near measurements are better
        T, W, Col = tsdf[s], weight[s], color[s]  # views into the full volume
        old = W[idx]
        total = old + wn
        T[idx] = (T[idx] * old + new * wn) / total
        near = np.abs(sdf) < trunc
        ni = tuple(q[near] for q in idx)
        mix = (wn[near] / total[near])[:, None]
        Col[ni] = Col[ni] * (1 - mix) + bgr[v[near], u[near], ::-1] * mix
        W[idx] = total
    return tsdf, weight, color, lo, voxel


def mesh(tsdf, weight, color, lo, voxel):
    from skimage.measure import marching_cubes
    from scipy.ndimage import binary_erosion
    # Without the erosion, the edge of the measured band shows up as a second wall behind each wall.
    seen = binary_erosion(weight > 0.12, np.ones((3, 3, 3)))
    if not (seen & (tsdf < 0)).any():
        raise RuntimeError("No surface found")
    p, faces, *_ = marching_cubes(tsdf, 0.0, mask=seen)
    # Drop small floating pieces
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]]])
    _, part = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(p),) * 2))
    keep = np.bincount(part)[part] >= 300
    faces = faces[keep[faces].all(1)]
    used = np.zeros(len(p), bool)
    used[faces] = True
    faces = (np.cumsum(used) - 1)[faces]
    p = p[used]
    c = color[tuple(np.round(p).astype(int).T)]
    return (p + 0.5) * voxel + lo, np.clip(c, 0, 255).astype(np.uint8), faces


def write_ply(path, xyz, rgb, faces):
    v = np.empty(len(xyz), [("p", "<f4", 3), ("c", "u1", 3)])
    v["p"], v["c"] = xyz, rgb
    f = np.empty(len(faces), [("n", "u1"), ("i", "<i4", 3)])
    f["n"], f["i"] = 3, faces
    head = ("ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(head.encode() + v.tobytes() + f.tobytes())
    tmp.replace(path)


def reconstruct(site, cams, frames, scales, use, clean, floor_y, progress):
    def load(k):
        i = use[k]
        img, *_ = site.load_upright(i, cams[i])
        d = clean(np.load(site.dir / "depth" / f"{i:05d}.npy").astype(np.float32) * scales[i])
        return img, d

    frames = [frames[i] for i in use]
    centers = np.array([f["C"] for f in frames])
    out = mesh(*fuse(frames, load, floor_y, centers, progress=progress))
    write_ply(site.dir / "mesh.ply", *out)
    return len(out[2])
