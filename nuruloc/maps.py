"""Occupancy grid maps, distance fields and ROS map_server I/O."""
import math
import os

import numpy as np
from numba import njit

FREE, OCCUPIED, UNKNOWN = 0, 1, 2
_BIG = 1e20


# ---------------------------------------------------------------------------
# Exact Euclidean distance transform (Felzenszwalb & Huttenlocher, 2012)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _edt_1d(f, n, d, v, z):
    """1-D squared distance transform via the lower envelope of parabolas."""
    k = 0
    v[0] = 0
    z[0] = -_BIG
    z[1] = _BIG
    for q in range(1, n):
        s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0 * q - 2.0 * v[k])
        while s <= z[k]:
            k -= 1
            s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0 * q - 2.0 * v[k])
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = _BIG
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        d[q] = (q - v[k]) * (q - v[k]) + f[v[k]]


@njit(cache=True)
def _edt_2d(occ):
    h, w = occ.shape
    n = max(h, w)
    out = np.empty((h, w), dtype=np.float64)
    f = np.empty(n, dtype=np.float64)
    d = np.empty(n, dtype=np.float64)
    v = np.empty(n, dtype=np.int64)
    z = np.empty(n + 1, dtype=np.float64)
    for x in range(w):  # columns
        for y in range(h):
            f[y] = 0.0 if occ[y, x] else _BIG
        _edt_1d(f, h, d, v, z)
        for y in range(h):
            out[y, x] = d[y]
    for y in range(h):  # rows
        for x in range(w):
            f[x] = out[y, x]
        _edt_1d(f, w, d, v, z)
        for x in range(w):
            out[y, x] = d[x]
    return out


def distance_field(occupied, resolution):
    """Distance in metres from each cell centre to the nearest occupied cell."""
    occ = np.ascontiguousarray(occupied, dtype=np.bool_)
    if not occ.any():
        return np.full(occ.shape, 1e6, dtype=np.float32)
    return (np.sqrt(_edt_2d(occ)) * resolution).astype(np.float32)


# ---------------------------------------------------------------------------
# Map container
# ---------------------------------------------------------------------------
class OccupancyMap:
    """2-D occupancy grid. Row 0 is the *bottom* of the map (smallest y).

    ``grid`` values: 0 free, 1 occupied, 2 unknown (as in ROS, unknown cells
    are never used to spawn particles).
    """

    def __init__(self, grid, resolution, origin=(0.0, 0.0)):
        self.grid = np.ascontiguousarray(grid, dtype=np.uint8)
        self.resolution = float(resolution)
        self.origin = (float(origin[0]), float(origin[1]))
        self.dist = distance_field(self.grid == OCCUPIED, self.resolution)
        iy, ix = np.nonzero(self.grid == FREE)
        self.free_xy = np.stack(
            [self.origin[0] + (ix + 0.5) * self.resolution,
             self.origin[1] + (iy + 0.5) * self.resolution], axis=1
        ).astype(np.float32)

    @property
    def height(self):
        return self.grid.shape[0]

    @property
    def width(self):
        return self.grid.shape[1]

    @property
    def extent(self):
        """(xmin, xmax, ymin, ymax) in metres, for matplotlib ``imshow``."""
        ox, oy = self.origin
        return (ox, ox + self.width * self.resolution,
                oy, oy + self.height * self.resolution)

    def world_to_cell(self, x, y):
        ix = np.floor((np.asarray(x) - self.origin[0]) / self.resolution).astype(int)
        iy = np.floor((np.asarray(y) - self.origin[1]) / self.resolution).astype(int)
        return ix, iy

    def clearance(self, x, y):
        """Distance to the nearest obstacle (metres); 0 outside the map."""
        ix, iy = self.world_to_cell(x, y)
        inside = (ix >= 0) & (iy >= 0) & (ix < self.width) & (iy < self.height)
        out = np.zeros(np.shape(ix), dtype=np.float32)
        out[inside] = self.dist[iy[inside], ix[inside]]
        return out

    def is_free(self, x, y):
        ix, iy = self.world_to_cell(x, y)
        inside = (ix >= 0) & (iy >= 0) & (ix < self.width) & (iy < self.height)
        out = np.zeros(np.shape(ix), dtype=bool)
        out[inside] = self.grid[iy[inside], ix[inside]] == FREE
        return out

    def sample_free(self, n, rng):
        """n poses (x, y, theta) uniformly over free space."""
        k = rng.integers(0, len(self.free_xy), size=n)
        xy = self.free_xy[k] + (rng.random((n, 2)) - 0.5) * self.resolution
        th = rng.uniform(-math.pi, math.pi, size=n)
        return np.column_stack([xy, th]).astype(np.float32)


# ---------------------------------------------------------------------------
# A procedural test map: lab + warehouse + offices (deliberately asymmetric so
# that global localization has a unique answer)
# ---------------------------------------------------------------------------
def make_warehouse_map(resolution=0.05):
    W, H = 24.0, 16.0
    nx, ny = int(round(W / resolution)), int(round(H / resolution))
    g = np.zeros((ny, nx), dtype=np.uint8)
    xs = (np.arange(nx) + 0.5) * resolution
    ys = (np.arange(ny) + 0.5) * resolution
    X, Y = np.meshgrid(xs, ys)

    def box(x0, y0, x1, y1):
        g[(X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)] = OCCUPIED

    def clear(x0, y0, x1, y1):
        g[(X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)] = FREE

    def pillar(cx, cy, r):
        g[(X - cx) ** 2 + (Y - cy) ** 2 <= r * r] = OCCUPIED

    t = 0.15  # wall thickness
    # outer walls
    box(0, 0, W, t); box(0, H - t, W, H); box(0, 0, t, H); box(W - t, 0, W, H)
    # lab | rest, with two doors
    box(9, 0, 9 + t, H); clear(9 - 0.1, 3.0, 9 + t + 0.1, 4.2); clear(9 - 0.1, 11.0, 9 + t + 0.1, 12.4)
    # warehouse | offices, one door
    box(9, 10, W, 10 + t); clear(15.0, 10 - 0.1, 16.4, 10 + t + 0.1)
    # lab: workbenches, a cabinet and pillars
    box(1.5, 1.5, 4.5, 2.3); box(2.0, 6.0, 2.8, 9.5); box(5.5, 12.5, 8.2, 13.3)
    box(0.15, 14.0, 1.2, 15.85); pillar(6.0, 5.0, 0.3); pillar(4.5, 11.0, 0.25)
    # warehouse: shelf rows of different lengths
    box(11.0, 2.0, 20.0, 2.6); box(11.0, 4.6, 22.0, 5.2); box(12.5, 7.2, 19.0, 7.8)
    pillar(21.5, 8.5, 0.35)
    # offices: partition with a gap, desks
    box(18.0, 10.0, 18.0 + t, 13.6); box(10.5, 13.5, 13.0, 14.3); box(19.5, 11.0, 20.5, 12.8)
    box(22.5, 14.5, 23.85, 15.85)
    return OccupancyMap(g, resolution, (0.0, 0.0))


# Waypoints that tour the three rooms of make_warehouse_map()
WAREHOUSE_WAYPOINTS = [
    (1.2, 4.0), (6.5, 3.2), (7.5, 8.5), (3.4, 9.9), (7.2, 11.5), (10.5, 11.7),
    (13.0, 11.8), (15.7, 11.6), (15.7, 8.6), (20.5, 8.6), (20.8, 6.2),
    (10.3, 6.2), (10.3, 3.4), (14.0, 3.4), (22.6, 3.4), (22.6, 1.0),
]


# ---------------------------------------------------------------------------
# ROS map_server format (YAML + PGM), as written by slam_toolbox / map_saver
# ---------------------------------------------------------------------------
def _parse_simple_yaml(text):
    out = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, val = (s.strip() for s in line.split(":", 1))
        if val.startswith("["):
            out[key] = [float(v) for v in val.strip("[]").split(",")]
        else:
            try:
                out[key] = float(val) if any(c in val for c in ".eE") else int(val)
            except ValueError:
                out[key] = val.strip("'\"")
    return out


def _read_pgm(path):
    with open(path, "rb") as fh:
        data = fh.read()
    tokens, pos = [], 0
    while len(tokens) < 4:  # magic, width, height, maxval (comments allowed)
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        start = pos
        while not data[pos:pos + 1].isspace():
            pos += 1
        tokens.append(data[start:pos])
    magic, w, h, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    pos += 1
    if magic == b"P5":
        dtype = np.uint8 if maxval < 256 else ">u2"
        img = np.frombuffer(data, dtype=dtype, count=w * h, offset=pos).reshape(h, w)
    elif magic == b"P2":
        img = np.array(data[pos:].split(), dtype=np.int64)[: w * h].reshape(h, w)
    else:
        raise ValueError(f"unsupported PGM type {magic!r}")
    return img.astype(np.float64) / maxval


def load_ros_map(yaml_path):
    """Load a ROS map_server map (``map.yaml`` + its image)."""
    with open(yaml_path) as fh:
        meta = _parse_simple_yaml(fh.read())
    img_path = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), meta["image"])
    px = _read_pgm(img_path)
    occ_p = px if int(meta.get("negate", 0)) else 1.0 - px
    grid = np.full(px.shape, UNKNOWN, dtype=np.uint8)
    grid[occ_p > float(meta.get("occupied_thresh", 0.65))] = OCCUPIED
    grid[occ_p < float(meta.get("free_thresh", 0.196))] = FREE
    origin = meta.get("origin", [0.0, 0.0, 0.0])
    return OccupancyMap(np.flipud(grid), float(meta["resolution"]), (origin[0], origin[1]))


def save_ros_map(omap, yaml_path):
    """Write an OccupancyMap as ROS map_server YAML + binary PGM."""
    base = os.path.splitext(yaml_path)[0]
    pgm = base + ".pgm"
    img = np.full(omap.grid.shape, 205, dtype=np.uint8)
    img[omap.grid == FREE] = 254
    img[omap.grid == OCCUPIED] = 0
    img = np.flipud(img)
    with open(pgm, "wb") as fh:
        fh.write(b"P5\n%d %d\n255\n" % (img.shape[1], img.shape[0]))
        fh.write(img.tobytes())
    with open(yaml_path, "w") as fh:
        fh.write(
            f"image: {os.path.basename(pgm)}\nmode: trinary\n"
            f"resolution: {omap.resolution}\n"
            f"origin: [{omap.origin[0]}, {omap.origin[1]}, 0.0]\n"
            "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n"
        )
