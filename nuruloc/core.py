"""Scalar math shared by every backend.

The functions in this module are written once, in plain Python, and then
compiled three ways:

* ``numba.njit``                 -> the multi-threaded CPU backend
* ``numba.cuda.jit(device=True)`` -> the CUDA backend (device functions)
* left as Python                 -> the CUDA simulator used by the tests

Keeping a single source of truth means the GPU kernels and the CPU reference
cannot silently drift apart.

Every float in here is kept in **float32** on purpose. On consumer and
datacentre GPUs alike, FP64 throughput is a small fraction of FP32 (1/32 on a
Colab T4), and one stray Python ``0.5`` literal promotes a whole expression to
double precision. ``tests/test_core_typing.py`` checks the compiled IR so a
regression is caught on a laptop without a GPU.
"""
import math

from numpy import float32 as f32

_HALF = f32(0.5)
_ONE = f32(1.0)
_ZERO = f32(0.0)
_NEG_HALF = f32(-0.5)
_SQRT_2PI = f32(2.5066282746310002)
_TINY = f32(1e-30)
_PI = f32(math.pi)
_TWO_PI = f32(2.0 * math.pi)


def march_ray(dist, res, ox, oy, x, y, ang, max_range, max_iters):
    """Cast one ray by sphere tracing ("ray marching") a distance field.

    ``dist[iy, ix]`` holds the distance in metres from the centre of cell
    (ix, iy) to the nearest occupied cell (0 inside obstacles). Because no
    obstacle is closer than that, the ray may jump forward by roughly that
    distance in one step instead of visiting every cell. In open space this
    needs a handful of steps where a cell-by-cell walk needs hundreds.

    Returns the range in metres, or ``max_range`` when nothing is hit.
    """
    h = dist.shape[0]
    w = dist.shape[1]
    c = math.cos(ang)
    s = math.sin(ang)
    inv_res = _ONE / res
    half = _HALF * res
    t = _ZERO
    for _ in range(max_iters):
        px = x + t * c
        py = y + t * s
        ix = int(math.floor((px - ox) * inv_res))
        iy = int(math.floor((py - oy) * inv_res))
        if ix < 0 or iy < 0 or ix >= w or iy >= h:
            return max_range
        d = dist[iy, ix]
        if d <= _ZERO:
            return t
        # Conservative step: the query point is not exactly at the cell
        # centre, so back off by one cell; never crawl slower than half a cell.
        step = d - res
        if step < half:
            step = half
        t = t + step
        if t >= max_range:
            return max_range
    return max_range


def beam_logp(z, zexp, max_range, z_hit, z_short, z_max, z_rand,
              sigma_hit, lambda_short):
    """Log-probability of one range reading under the classic beam model.

    Mixture of four causes (Thrun, Burgard & Fox, *Probabilistic Robotics*,
    ch. 6.3), with the same parameter names as ROS 2 ``nav2_amcl``:
    a Gaussian around the expected range, unexpected short returns (people,
    chairs), max-range dropouts and uniform noise.
    """
    dz = z - zexp
    p = z_hit * math.exp(_NEG_HALF * dz * dz / (sigma_hit * sigma_hit)) / (
        sigma_hit * _SQRT_2PI)
    if z < zexp:
        p = p + z_short * lambda_short * math.exp(-lambda_short * z)
    if z >= max_range:
        p = p + z_max
    else:
        p = p + z_rand / max_range
    return math.log(p + _TINY)


def wrap_angle(a):
    """Wrap an angle to [-pi, pi)."""
    return a - _TWO_PI * f32(math.floor((a + _PI) / _TWO_PI))
