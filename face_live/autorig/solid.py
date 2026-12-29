# SPDX-License-Identifier: GPL-3.0-or-later
"""The model as a block of filled cubes. Works for open meshes, many pieces and clothes over skin alike. Needs only NumPy."""
import numpy as np

AROUND = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z])


def surface_points(co, tri, step):
    """Points on every triangle, never further apart than step."""
    corners = co[tri]
    longest = np.linalg.norm(corners - np.roll(corners, 1, 1), axis=2).max(1)
    parts = np.maximum(np.ceil(longest / step), 1).astype(int)
    out = []
    for n in np.unique(parts):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        inside = i + j <= n
        mix = np.stack((i[inside], j[inside], n - i[inside] - j[inside]), 1) / n
        group = corners[parts == n]
        for piece in np.array_split(group, max(1, len(group) * len(mix) // 2_000_000)):  # keeps memory low
            out.append(np.einsum("pk,tkc->tpc", mix, piece).reshape(-1, 3))
    return np.concatenate(out)


def outside(wall):
    """Everything that can be reached from the border without going through the wall."""
    free, reached = ~wall, np.zeros_like(wall)
    reached[[0, -1]] = reached[:, [0, -1]] = reached[:, :, [0, -1]] = True
    before = -1
    while (now := int(reached.sum())) != before:
        before = now
        for axis in range(3):
            r, f = np.moveaxis(reached, axis, 0), np.moveaxis(free, axis, 0)
            for i in range(1, len(r)):
                r[i] |= r[i - 1] & f[i]
            for i in range(len(r) - 2, -1, -1):
                r[i] |= r[i + 1] & f[i]
    return reached


def enclosed(wall):
    """For meshes with holes: cubes that have the surface on both sides along at least two axes."""
    votes = np.zeros(wall.shape, np.int8)
    for axis in range(3):
        ahead = np.maximum.accumulate(wall, axis)
        behind = np.flip(np.maximum.accumulate(np.flip(wall, axis), axis), axis)
        votes += ahead & behind
    return votes >= 2


MOST = 200_000  # cubes. A person fills 45000 to 110000


class Solid:
    def __init__(self, co, tri, count=160):
        """co: vertices in the world, tri: vertex numbers of the triangles, count: cubes along the longest side."""
        low, high = co.min(0), co.max(0)
        self.size = float((high - low).max()) / count
        while (cubes := self.fill(co, tri, low, high)) > MOST:  # a bust or a box is rounder than a person: bigger cubes do
            self.size *= 1.02 * (cubes / MOST) ** (1 / 3)
        self.cells = np.argwhere(self.filled)
        number = np.full(self.filled.shape, -1, np.int32)
        number[self.filled] = np.arange(len(self.cells))
        self.number = number
        self.at = self.low + (self.cells + .5) * self.size
        self.next = number[tuple((self.cells[:, None] + AROUND).transpose(2, 0, 1))]
        self.far = np.linalg.norm(AROUND, axis=1).astype(np.float32) * self.size

    def fill(self, co, tri, low, high):
        self.low = low - 2 * self.size
        shape = np.ceil((high - low) / self.size).astype(int) + 5
        wall = np.zeros(shape, bool)
        wall[tuple(((surface_points(co, tri, self.size * .7) - self.low) / self.size).astype(int).T)] = True
        filled = ~outside(wall)
        hull = enclosed(wall)
        if filled.sum() - wall.sum() < .5 * (hull & ~wall).sum():  # the outside ran in through a hole
            filled = hull | wall
        self.filled = filled
        return np.count_nonzero(filled)

    def nearest(self, points):
        """Numbers of the cubes closest to some points."""
        points = np.atleast_2d(points)
        cell = np.clip(((points - self.low) / self.size).astype(int), 0, np.array(self.filled.shape) - 1)
        out = self.number[tuple(cell.T)]
        for i in np.flatnonzero(out < 0):
            out[i] = ((self.at - points[i]) ** 2).sum(1).argmin()
        return out

    def distance(self, seeds, start=0.0, limit=np.inf):
        """Length of the shortest way through the solid from the seeds to every cube."""
        d = np.full(len(self.cells) + 1, np.inf, np.float32)  # the last one stands for "no cube there"
        d[seeds] = start
        waiting = np.zeros(len(d), bool)
        waiting[seeds] = True
        front = start
        while (active := np.flatnonzero(waiting)).size:
            front = max(front, float(d[active].min())) + self.size  # near ones first, so few cubes are done twice
            active = active[d[active] <= front]
            waiting[active] = False
            near = self.next[active].ravel()
            way = (d[active][:, None] + self.far).ravel()
            better = (way < d[near] - 1e-6) & (near >= 0) & (way < limit)
            near, way = near[better], way[better]
            order = np.argsort(-way)  # of several ways to one cube the shortest is written last
            d[near[order]] = way[order]
            waiting[near] = True
        return d[:-1]

    def depth(self):
        """How many cubes lie between a cube and the outside."""
        left, out = self.filled.copy(), np.zeros(len(self.cells), np.int16)
        while left.any():
            out += left[tuple(self.cells.T)]
            left[1:-1, 1:-1, 1:-1] &= (left[2:, 1:-1, 1:-1] & left[:-2, 1:-1, 1:-1] & left[1:-1, 2:, 1:-1] & left[1:-1, :-2, 1:-1]
                                       & left[1:-1, 1:-1, 2:] & left[1:-1, 1:-1, :-2])
        return out

    def tips(self, most=12, least=.12):
        """The ends of the model, furthest first: hands, feet, head, tail. least: how far from the others, in model heights.
        Returns the middle, how far every cube is from it, and {end: how far every cube is from it}."""
        depth = self.depth()
        center = int(depth.argmax())
        d = first = self.distance([center])
        if np.isinf(d).any():  # loose pieces do not count
            d = first = np.where(np.isinf(d), -1, d)
        tall, out = np.ptp(self.at[:, 2]), {}
        while len(out) < most:
            tip = int(d.argmax())
            if d[tip] < least * tall:
                break
            out[tip] = self.distance([tip])
            d = np.minimum(d, out[tip])
            d[first < 0] = -1
        return center, first, out

    def shell(self):
        """(vertices, four-sided faces) of its surface, which is always closed."""
        faces = []
        for axis in range(3):
            around = np.array([(0, 0), (1, 0), (1, 1), (0, 1)])
            for side in (0, 1):
                step = np.zeros(3, int)
                step[axis] = 2 * side - 1
                open_ = self.cells[~self.filled[tuple((self.cells + step).T)]]
                corner = np.insert(around if side else around[::-1], axis, side, axis=1)
                faces.append(open_[:, None] + corner)
        spots, faces = np.unique(np.concatenate(faces).reshape(-1, 3), axis=0, return_inverse=True)
        return self.low + spots * self.size, faces.reshape(-1, 4)
