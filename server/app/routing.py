"""A* over the walkable grid."""
import heapq

import cv2
import numpy as np

from . import config
from .mapping import BLOCKED, FREE


class Grid:
    def __init__(self, npz, edits=()):
        self.state = npz["state"].copy()
        self.walked = npz["walked"].copy()
        self.origin, self.cell = npz["origin"], float(npz["cell"])
        self.floor_y = float(npz["floor_y"])
        forced = np.zeros(self.state.shape, bool)
        for e in edits:  # rectangles drawn by hand on the map page
            (x0, z0), (x1, z1) = self.to_cell(e["x0"], e["z0"]), self.to_cell(e["x1"], e["z1"])
            s = np.s_[max(0, min(z0, z1)):max(0, max(z0, z1) + 1), max(0, min(x0, x1)):max(0, max(x0, x1) + 1)]
            self.state[s] = BLOCKED if e["blocked"] else FREE
            forced[s] = e["blocked"]
            if e["blocked"]:
                self.walked[s] = 0
        # Unknown cells are never walkable.
        self.dist = self._distance(self.state == FREE)
        # The walked line stays usable where the clearance would close a narrow door,
        # but never within the clearance of something blocked by hand.
        near_forced = self._distance(~forced) < config.CLEARANCE_M
        self.ok = (self.dist >= config.CLEARANCE_M) | ((self.walked > 0) & ~near_forced)
        self.ok &= ~forced
        self.cost = 1 + 2.0 * np.clip(1 - self.dist / (2 * config.CLEARANCE_M), 0, 1)

    def _distance(self, free):
        padded = np.pad(free.astype(np.uint8), 1)  # outside the map counts as blocked
        return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1] * self.cell

    def to_cell(self, x, z):
        return (int(np.floor((x - self.origin[0]) / self.cell)), int(np.floor((z - self.origin[1]) / self.cell)))

    def to_world(self, c):
        return [round(float(self.origin[0] + (c[0] + 0.5) * self.cell), 3),
                round(float(self.origin[1] + (c[1] + 0.5) * self.cell), 3)]

    def nearest_ok(self, c, max_m):
        zs, xs = np.nonzero(self.ok)
        if len(xs) == 0:
            return None
        d = np.hypot(xs - c[0], zs - c[1])
        i = d.argmin()
        return (int(xs[i]), int(zs[i])) if d[i] * self.cell <= max_m else None

    def route(self, start_xz, goal_xz):
        """List of [x, z] corner points, or None if there is no safe way."""
        s = self.nearest_ok(self.to_cell(*start_xz), 1.0)
        t = self.nearest_ok(self.to_cell(*goal_xz), 1.0)
        if s is None or t is None:
            return None
        h, w = self.ok.shape
        best, came, heap = {s: 0.0}, {}, [(0.0, s)]
        steps = [(dx, dz, np.hypot(dx, dz)) for dx in (-1, 0, 1) for dz in (-1, 0, 1) if dx or dz]
        done = set()
        while heap:
            _, c = heapq.heappop(heap)
            if c in done:
                continue
            if c == t:
                break
            done.add(c)
            for dx, dz, n in steps:
                x, z = c[0] + dx, c[1] + dz
                if not (0 <= x < w and 0 <= z < h) or not self.ok[z, x]:
                    continue
                if dx and dz and not (self.ok[c[1], x] and self.ok[z, c[0]]):
                    continue  # do not cut corners
                g = best[c] + n * self.cost[z, x]
                if g < best.get((x, z), np.inf):
                    best[(x, z)], came[(x, z)] = g, c
                    heapq.heappush(heap, (g + np.hypot(x - t[0], z - t[1]), (x, z)))
        if t not in best:
            return None
        path = [t]
        while path[-1] != s:
            path.append(came[path[-1]])
        return [self.to_world(c) for c in self._simplify(path[::-1])]

    def _clear(self, a, b, limit):
        n = max(abs(a[0] - b[0]), abs(a[1] - b[1])) * 2 + 1
        xs = np.round(np.linspace(a[0], b[0], n)).astype(int)
        zs = np.round(np.linspace(a[1], b[1], n)).astype(int)
        return self.ok[zs, xs].all() and self.cost[zs, xs].max() <= limit + 0.15

    def _simplify(self, path):
        """Fewest straight legs that stay walkable and no closer to walls than the path itself."""
        out, i = [path[0]], 0
        while i < len(path) - 1:
            j = i + 1
            for k in range(len(path) - 1, i + 1, -1):
                if self._clear(path[i], path[k], max(self.cost[c[1], c[0]] for c in path[i:k + 1])):
                    j = k
                    break
            out.append(path[j])
            i = j
        return out
