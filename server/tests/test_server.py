import json
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import config, geometry as g, main
from app.mapping import FREE
from simworld import GAP_Z, WALL_X, World, camera, phone_camera

ROLL = np.pi / 2  # a phone held upright has a sideways sensor


class SimDepth:
    """True depth, but 15 % too long and noisy: the server must correct the scale."""
    def __init__(self, world, poses):
        self.world, self.poses, self.rng = world, poses, np.random.default_rng(0)

    def infer(self, rgb, f_px, key):
        R, C = self.poses[int(key)]
        d = np.rot90(self.world.render(R, C)[1], g.upright_turns(R))
        assert d.shape == rgb.shape[:2]
        return d * 1.15 * (1 + self.rng.normal(0, .01, d.shape))


def jpeg(img):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def post(c, path, img, cam):
    return c.post(path, files={"image": ("i.jpg", jpeg(img), "image/jpeg")}, data={"camera": json.dumps(cam)})


@pytest.fixture(scope="module")
def nav(tmp_path_factory):
    config.DATA_DIR = tmp_path_factory.mktemp("data")
    world, poses = World(), []
    # Walk: near the first corner, up, through the gap, down the other side; then back.
    corners = np.array([[1.2, 1.0], [1.2, 4.2], [6.6, 4.2], [6.6, 1.0]])
    for path in (corners, corners[::-1]):
        for a, b in zip(path[:-1], path[1:]):
            n = int(np.linalg.norm(b - a) / 0.35)
            yaw = np.arctan2(b[1] - a[1], b[0] - a[0])
            for k in range(n):
                x, z = a + (b - a) * k / n
                poses.append((camera(yaw + 0.35 * np.sin(k), roll=ROLL), np.array([x, 1.4, z])))
    main.estimator = SimDepth(world, poses)
    c = TestClient(main.app)
    assert c.post("/sites/room/start").status_code == 200
    for R, C in poses:
        assert post(c, "/sites/room/keyframes", world.render(R, C)[0], phone_camera(R, C)).status_code == 200
    c.post("/sites/room/destinations", json=dict(name="Desk", x=6.6, z=1.0))
    c.post("/sites/room/build")
    for _ in range(600):
        st = c.get("/sites/room/status").json()
        if st["state"] != "building":
            break
        time.sleep(0.5)
    assert st["state"] == "ready", st
    print(len(poses), st)
    return c, world, st


def test_upright_turns():
    for roll, k in ((0, 0), (np.pi / 2, 1), (np.pi, 2), (-np.pi / 2, 3)):
        R = camera(0.3, roll=roll)
        turns = g.upright_turns(R)
        K, R2, _ = g.rotate_camera(np.array([[500, 0, 300], [0, 510, 200], [0, 0, 1.]]), R, (640, 480), turns)
        assert np.allclose(R2, camera(0.3)), roll
        assert np.isclose(np.linalg.det(R2), 1)


def test_scale_and_floor(nav):
    _, _, st = nav
    assert abs(st["depth_scale"] - 1 / 1.15) < 0.02
    assert abs(st["floor_y"]) < 0.05


def test_mesh_lies_on_the_real_surfaces(nav):
    c, world, st = nav
    assert st["triangles"] > 10_000
    raw = c.get("/sites/room/mesh.ply").content
    head, body = raw.split(b"end_header\n", 1)
    n = int(head.split(b"element vertex ")[1].split()[0])
    p = np.frombuffer(body, [("p", "<f4", 3), ("c", "u1", 3)], n)["p"]
    off = np.min([np.abs(p[:, ax] - v) for ax, v, *_ in world.rects], axis=0)
    print("mesh", n, "vertices, error m median/95%", np.median(off), np.percentile(off, 95))
    assert np.median(off) < .03 and np.percentile(off, 95) < .10


def test_reuse_depth_does_not_run_the_model(nav):
    c, *_ = nav
    keep, main.estimator = main.estimator, None
    try:
        c.post("/sites/room/build?reuse_depth=true")
        while (st := c.get("/sites/room/status").json())["state"] == "building":
            time.sleep(.3)
        assert st["state"] == "ready", st
    finally:
        main.estimator = keep


def test_grid_matches_room(nav):
    grid = main.load_grid(main.Site("room"))
    zs, xs = np.nonzero(grid.ok)
    x, z = grid.origin[0] + (xs + .5) * grid.cell, grid.origin[1] + (zs + .5) * grid.cell
    assert (x > .2).all() and (x < 7.8).all() and (z > .2).all() and (z < 4.8).all()
    assert not ((np.abs(x - WALL_X) < .25) & (z < GAP_Z - .1)).any()


def test_route_goes_through_gap(nav):
    c, *_ = nav
    r = c.post("/sites/room/route", json=dict(x=1.2, z=1.0, destination="Desk")).json()
    assert r["ok"]
    p = np.array(r["waypoints"])
    print(p.tolist())
    for a, b in zip(p[:-1], p[1:]):
        for s in np.linspace(0, 1, 60):
            x, z = a + s * (b - a)
            assert not (abs(x - WALL_X) < .25 and z < GAP_Z + .2)
    assert np.linalg.norm(p[-1] - [6.6, 1.0]) < .3


def test_localize_new_views_in_new_session(nav):
    c, world, _ = nav
    rng, errs = np.random.default_rng(5), []
    yaw_ms, t_ms = 2.1, np.array([3., .2, -7.])  # map <- session
    spots = [(1.4, 2.0, 1.5), (1.0, 3.2, 1.3), (3.0, 4.4, .1), (5.0, 4.1, -.1), (6.4, 3.0, -1.5), (6.8, 2.2, 1.7)]
    for x, z, yaw in spots:
        R, C = camera(yaw + rng.normal(0, .1), rng.uniform(.1, .3), ROLL), np.array([x, 1.35, z])
        Rs, Cs = g.R_yaw(yaw_ms).T @ R, g.R_yaw(yaw_ms).T @ (C - t_ms)
        r = post(c, "/sites/room/localize", world.render(R, C)[0], phone_camera(Rs, Cs)).json()
        assert r["ok"], r
        errs.append(np.linalg.norm(np.array(r["position"]) - C))
        back = g.R_yaw(r["yaw"]) @ Cs + r["t"]
        assert np.linalg.norm(back - C) < .15
        assert abs(np.degrees(np.angle(np.exp(1j * (r["yaw"] - yaw_ms))))) < 2
    print("errors m", np.round(errs, 3))
    assert max(errs) < .15


def test_unknown_place_is_refused(nav):
    c, *_ = nav
    other = World(seed=99)
    for yaw in (0, 1.5, 3):
        R, C = camera(yaw, roll=ROLL), np.array([1.5, 1.4, 2.5])
        assert not post(c, "/sites/room/localize", other.render(R, C)[0], phone_camera(R, C)).json()["ok"]


def test_wrong_gravity_is_refused(nav):
    c, world, _ = nav
    R, C = camera(1.5, roll=ROLL), np.array([1.3, 1.4, 2.0])
    lean = cv2.Rodrigues(np.array([.2, 0, 0]))[0]
    r = post(c, "/sites/room/localize", world.render(R, C)[0], phone_camera(lean @ R, C)).json()
    assert r["reason"] == "gravity_mismatch"


def test_blocking_by_hand_closes_the_route(nav):
    c, *_ = nav
    c.post("/sites/room/edits", json=dict(x0=3.8, z0=3.3, x1=4.2, z1=5.1, blocked=True))
    ask = lambda: c.post("/sites/room/route", json=dict(x=1.2, z=1.0, destination="Desk")).json()["ok"]
    assert not ask()
    c.delete("/sites/room/edits")
    assert ask()


def test_bad_requests(nav):
    c, *_ = nav
    assert c.get("/sites/nope/status").status_code == 404
    assert c.post("/sites/a.b/start").status_code == 422
    assert c.post("/sites/room/keyframes", files={"image": ("i", b"x")}, data={"camera": "{}"}).status_code == 422
    config.API_KEY = "k"
    try:
        assert c.get("/sites/room/status").status_code == 401
        assert c.get("/sites/room/status", headers={"X-API-Key": "k"}).status_code == 200
    finally:
        config.API_KEY = ""


def test_save_map_picture(nav, tmp_path_factory):
    c, *_ = nav
    r = c.get("/sites/room/map.png")
    open("/tmp/map.png", "wb").write(r.content)
    assert (main.load_grid(main.Site("room")).state == FREE).sum() > 500


def test_tracking_jump_is_repaired():
    """ARCore jumps by metres halfway: both halves must end up in one map, saved places included."""
    from app import align, features
    world, poses = World(), []
    for turn in (0, 1):
        for k in range(9):
            poses.append((camera(np.pi / 2 + .5 * np.sin(k), roll=ROLL), np.array([1.0 + .25 * k, 1.4, 1.2 + .1 * turn])))
    yaw, t = .6, np.array([4., .3, -3.])
    frames, points = [], []
    for i, (R, C) in enumerate(poses):
        img, depth = world.render(R, C)
        k = g.upright_turns(R)
        K, Ru, _ = g.rotate_camera(np.array([[480., 0, 319.5], [0, 480., 239.5], [0, 0, 1]]), R, (640, 480), k)
        pts, desc = features.extract(np.ascontiguousarray(np.rot90(img, k)))
        u = np.round(pts).astype(int)
        z = np.rot90(depth, k)[u[:, 1].clip(0, 639), u[:, 0].clip(0, 479)]
        X = np.column_stack([(pts - K[[0, 1], 2]) / 480., np.ones(len(z))]) * z[:, None] @ Ru.T + C
        if i >= 9:
            Ru, C, X = g.R_yaw(yaw) @ Ru, g.R_yaw(yaw) @ C + t, X @ g.R_yaw(yaw).T + t
        frames.append(dict(K=K, R=Ru, C=C, pts=pts, desc=desc))
        points.append(X)
    moves, piece = align.solve(frames, points)
    assert max(piece) == 1 and None not in moves
    fixed = np.array([g.R_yaw(m[0]) @ f["C"] + m[1] for f, m in zip(frames, moves)])
    true = np.array([C for _, C in poses])
    gaps = np.linalg.norm(fixed[:, None] - fixed, axis=-1) - np.linalg.norm(true[:, None] - true, axis=-1)
    print("largest error between any two cameras", np.abs(gaps).max())
    assert np.abs(gaps).max() < .1


def test_failed_pictures_are_kept(nav):
    c, *_ = nav
    R, C = camera(1.5, roll=ROLL), np.array([1.5, 1.4, 2.5])
    assert not post(c, "/sites/room/localize", World(seed=99).render(R, C)[0], phone_camera(R, C)).json()["ok"]
    assert list((main.Site("room").dir / "failed").glob("*.jpg"))


def test_small_flat_patch_does_not_tip_the_camera():
    """Matches on one small flat thing: "up" from the phone must keep the position right."""
    from app.localize import solve_pose
    rng, errs = np.random.default_rng(3), []
    K = np.array([[1446., 0, 540], [0, 1446., 960], [0, 0, 1]])
    for _ in range(10):
        Rs, Cs, yaw, t = camera(rng.uniform(-3, 3), .2), rng.uniform(-3, 3, 3), rng.uniform(-3, 3), rng.uniform(-9, 9, 3)
        p = np.column_stack([rng.uniform(-.15, .15, (150, 2)), np.full(150, 1.8)])
        uv = p[:, :2] / p[:, 2:] * 1446 + K[:2, 2] + rng.normal(0, 1, (150, 2))
        world = (p @ Rs.T + Cs) @ g.R_yaw(yaw).T + t + rng.normal(0, .004, (150, 3))
        world[:50] += rng.uniform(-2, 2, (50, 3))  # wrong matches
        rvec, tvec, inl = solve_pose(world, uv, K, Rs)
        errs.append(np.linalg.norm(-cv2.Rodrigues(rvec)[0].T @ tvec.ravel() - (g.R_yaw(yaw) @ Cs + t)))
        assert len(inl) >= 60  # this noise leaves about 80 of the 100 right ones within 6 px
    assert max(errs) < .15, errs


def _seen(rng, Rs, Cs, yaw, t, n):
    """n matches of points about 2 m in front of a camera, in a map turned by yaw and moved by t."""
    K = np.array([[1446., 0, 540], [0, 1446., 960], [0, 0, 1]])
    p = np.column_stack([rng.uniform(-.5, .5, (n, 2)), rng.uniform(1.5, 2.5, n)])
    uv = p[:, :2] / p[:, 2:] * 1446 + K[:2, 2] + rng.normal(0, .5, (n, 2))
    return K, (p @ Rs.T + Cs) @ g.R_yaw(yaw).T + t, uv


def test_two_possible_places_are_noticed():
    """A door seen at two angles during the scan supports two positions."""
    from app.localize import MAX_APART_M, other_place, solve_pose
    rng, Rs, Cs = np.random.default_rng(4), camera(.4, .2), np.array([1., 1.4, 2.])
    K, X1, u1 = _seen(rng, Rs, Cs, .3, np.array([2., 0, 1.]), 120)
    _, X2, u2 = _seen(rng, Rs, Cs, .7, np.array([3., 0, 1.]), 70)
    for X, u, two in ((X1, u1, False), (np.vstack([X1, X2]), np.vstack([u1, u2]), True)):
        rvec, tvec, _ = solve_pose(X, u, K, Rs)
        assert (other_place(X, u, K, Rs, rvec, tvec) > MAX_APART_M) == two


def test_depth_of_two_models_is_never_mixed(tmp_path):
    from types import SimpleNamespace
    from app.mapping import _depth

    class Together:
        name, calls = "together", 0

        def infer_all(self, pictures, frames, piece):
            self.calls += 1
            for i, _ in enumerate(pictures):
                yield i, np.full((4, 3), 2.)

    (tmp_path / "depth").mkdir()
    for i in range(3):  # an old map, made by Depth Pro 2
        np.save(tmp_path / "depth" / f"{i:05d}.npy", np.full((4, 3), 1.))
    site, model = SimpleNamespace(dir=tmp_path, load_upright=lambda i, c: (np.zeros((4, 3, 3), np.uint8),)), Together()
    for _ in range(2):  # the second time its own depth is used again
        assert _depth(site, model, [{}] * 3, [{}] * 3, [0] * 3, lambda *a: None, True) == "together"
    assert model.calls == 1
    assert all(np.load(p).max() == 2 for p in (tmp_path / "depth").glob("*.npy"))


def test_small_depth_map_is_put_back_on_the_picture():
    from app.depth import _enlarge
    K, k = np.array([[1446., 0, 540], [0, 1446., 960], [0, 0, 1]]), np.array([[390., 0, 147], [0, 390., 259], [0, 0, 1]])
    v = np.arange(518)[:, None] * np.ones((1, 294))
    ray = (v - k[1, 2]) / k[1, 1]  # depth that grows down the picture
    d = _enlarge(2 + ray, k, K, (1920, 1080))
    want = 2 + (np.arange(1920) - 960) / 1446
    ok = d[:, 540] > 0
    assert d.shape == (1920, 1080) and ok.mean() > .98 and np.abs(d[ok, 540] - want[ok]).max() < .01
