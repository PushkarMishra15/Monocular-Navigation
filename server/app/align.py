"""Repair ARCore jumps.

When ARCore loses tracking during a scan it can carry on metres away from where it was. The walk
is then in pieces that do not fit together. Here the walk is cut at each jump, and the pieces are
put back using places that more than one piece has seen.
"""
import cv2
import numpy as np

from . import features, geometry as g

JUMP_M = 1.4      # the app aims for a picture every 0.35 m; slow Wi-Fi stretches that to about 1 m
MIN_INLIERS = 25


def split(frames):
    """Piece number of every frame."""
    piece, out = 0, [0]
    for a, b in zip(frames[:-1], frames[1:]):
        piece += np.linalg.norm(b["C"] - a["C"]) > JUMP_M
        out.append(int(piece))
    return out


def _pose(points, frame, matches):
    p3, p2 = np.float64([points[j][k] for j, k, _ in matches]), np.float64([frame["pts"][q] for *_, q in matches])
    ok, rvec, tvec, inl = cv2.solvePnPRansac(p3, p2, frame["K"], None, iterationsCount=3000,
                                             reprojectionError=6.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < MIN_INLIERS:
        return None
    inl = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(p3[inl], p2[inl], frame["K"], None, rvec, tvec)
    R = cv2.Rodrigues(rvec)[0].T
    turn = R @ frame["R"].T
    if g.tilt_deg(turn) > 6:  # both pieces know which way is up
        return None
    yaw = g.yaw_of(turn)
    C = -R @ tvec.ravel()
    return yaw, C - g.R_yaw(yaw) @ frame["C"], len({matches[k][2] for k in inl})


def _links(frames, points, piece):
    """(piece a, piece b, yaw, t, inliers): how to move piece b so that it fits piece a."""
    found, piece = [], np.array(piece)
    owner = np.concatenate([np.full(len(f["desc"]), i) for i, f in enumerate(frames)])
    desc = np.concatenate([f["desc"] for f in frames])
    for other in range(piece.max() + 1):
        keep = piece[owner] == other
        if keep.sum() < 50:
            continue
        index = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
        index.add([desc[keep]])
        index.train()
        own = owner[keep]
        for i in np.nonzero(piece != other)[0]:
            pick = np.arange(0, len(frames[i]["desc"]), max(1, len(frames[i]["desc"]) // 1500))
            if len(pick) < 50:
                continue
            votes = np.zeros(len(frames))
            for m in index.knnMatch(frames[i]["desc"][pick], k=2):
                if len(m) == 2 and m[0].distance < 0.85 * m[1].distance:
                    votes[own[m[0].trainIdx]] += 1
            matches = []
            for j in np.argsort(-votes)[:3]:
                if votes[j] >= 8:
                    m = features.match(frames[i]["desc"][pick], frames[j]["desc"], 0.8)
                    matches += [(j, int(k), int(pick[q])) for q, k in m if np.isfinite(points[j][k, 0])]
            if len(matches) >= MIN_INLIERS:
                r = _pose(points, frames[i], matches)
                if r:
                    found.append((other, int(piece[i]), *r))
    return found


def _invert(yaw, t):
    return -yaw, -g.R_yaw(-yaw) @ t


def _agree(links, here):
    """Largest group of links that put `here` in the same place, as (weight, yaw, t, count)."""
    best = None
    for l in links:
        same = [m for m in links if np.linalg.norm((g.R_yaw(m[0]) @ here + m[1]) - (g.R_yaw(l[0]) @ here + l[1])) < 0.6
                and abs(np.angle(np.exp(1j * (m[0] - l[0])))) < np.radians(8)]
        w = sum(m[2] for m in same)
        if best is None or w > best[0]:
            top = np.array([m[2] for m in same], float)
            yaw = l[0] + np.average([np.angle(np.exp(1j * (m[0] - l[0]))) for m in same], weights=top)
            at = np.average([g.R_yaw(m[0]) @ here + m[1] for m in same], axis=0, weights=top)
            best = (w, yaw, at - g.R_yaw(yaw) @ here, len(same))
    return best


def solve(frames, points):
    """Per frame: (yaw, t) that moves it into the common map, or None if its piece fits nowhere."""
    piece = split(frames)
    n = max(piece) + 1
    if n == 1:
        return [(0.0, np.zeros(3))] * len(frames), piece
    links = _links(frames, points, piece)
    centre = [np.mean([f["C"] for f, p in zip(frames, piece) if p == k], axis=0) for k in range(n)]
    size = [piece.count(k) for k in range(n)]
    root = int(np.argmax(size))
    done = {root: (0.0, np.zeros(3))}
    while len(done) < n:
        best = None
        for b in range(n):
            if b in done:
                continue
            options = []
            for x, y, yaw, t, w in links:
                if {x, y} & set(done) and b in (x, y):
                    a = x if y == b else y
                    if a not in done:
                        continue
                    if x == b:
                        yaw, t = _invert(yaw, t)
                    ya, ta = done[a]
                    options.append((ya + yaw, g.R_yaw(ya) @ t + ta, w))
            r = _agree(options, centre[b]) if options else None
            # One very strong view, or two that agree
            if r and (r[3] >= 2 or r[0] >= 80) and (best is None or r[0] > best[1][0]):
                best = b, r
        if best is None:
            break
        done[best[0]] = best[1][1], best[1][2]
    return [done.get(p) for p in piece], piece
