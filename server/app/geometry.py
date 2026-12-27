"""Poses and image orientation.

World frames come from ARCore: metres, right-handed, +Y up.
The phone sends poses with the OpenGL camera convention (x right, y up, looking along -z).
Inside the server every camera uses the OpenCV convention (x right, y down, looking along +z).
"""
import numpy as np

_GL_TO_CV = np.diag([1.0, -1.0, -1.0])


def quat_to_R(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pose_from_phone(t, q):
    """Phone pose -> (R_world_cam, C) in the OpenCV camera convention."""
    return quat_to_R(q) @ _GL_TO_CV, np.asarray(t, float)


def upright_turns(R_wc: np.ndarray) -> int:
    """Number of 90 degree counter-clockwise turns (np.rot90) that make world-up point up."""
    up = R_wc.T @ np.array([0.0, 1.0, 0.0])
    if np.hypot(up[0], up[1]) < 0.2:  # looking almost straight up or down
        return 0
    # Angle of world-up in the image, 0 = image up, growing clockwise.
    ang = np.degrees(np.arctan2(up[0], -up[1]))
    return int(np.round(ang / 90.0)) % 4


def rotate_camera(K, R_wc, size, k):
    """Camera (K, R) of an image of size (w, h) after np.rot90(image, k)."""
    K, R, (w, h) = K.copy(), R_wc.copy(), size
    for _ in range(k % 4):
        # One CCW turn: new u = v, new v = (w - 1) - u
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        K = np.array([[fy, 0, cy], [0, fx, (w - 1) - cx], [0, 0, 1.0]])
        # new x axis = old y axis, new y axis = -(old x axis)
        R = R @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
        w, h = h, w
    return K, R, (w, h)


def yaw_of(R) -> float:
    """Rotation about +Y closest to R."""
    return float(np.arctan2(R[0, 2] - R[2, 0], R[0, 0] + R[2, 2]))


def R_yaw(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def tilt_deg(R) -> float:
    """Angle between +Y before and after R."""
    return float(np.degrees(np.arccos(np.clip(R[1, 1], -1, 1))))
