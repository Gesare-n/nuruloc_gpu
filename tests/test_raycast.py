import math

import numpy as np

from nuruloc.backends import loglik_numba, loglik_numpy, raycast_numba
from nuruloc.maps import OCCUPIED, OccupancyMap, make_warehouse_map
from nuruloc.sensor import BeamModel, LidarSpec
from nuruloc.sim import raycast_exact, scan_exact

f32 = np.float32


def _box_room():
    g = np.zeros((100, 100), np.uint8)  # 5 m x 5 m at 5 cm
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = OCCUPIED
    return OccupancyMap(g, 0.05)


def test_exact_raycast_in_a_box():
    m = _box_room()
    # from the centre the inner wall faces are 2.45 m away along the axes
    for ang, expect in [(0, 2.45), (math.pi / 2, 2.45), (math.pi, 2.45), (-math.pi / 2, 2.45)]:
        r = raycast_exact(m.grid, 0.05, 0.0, 0.0, 2.5, 2.5, ang, 12.0)
        assert abs(r - expect) < 1e-6
    r = raycast_exact(m.grid, 0.05, 0.0, 0.0, 2.5, 2.5, math.pi / 4, 12.0)
    assert abs(r - 2.45 * math.sqrt(2)) < 1e-6


def test_ray_marching_agrees_with_exact_traversal():
    m = make_warehouse_map()
    lid = LidarSpec()
    rng = np.random.default_rng(0)
    poses = m.sample_free(200, rng)
    poses = poses[m.clearance(poses[:, 0], poses[:, 1]) > 0.2]
    marched = raycast_numba(poses, lid.angles, m, lid.max_range)
    exact = np.array([scan_exact(m, p, lid.angles, lid.max_range) for p in poses])
    err = np.abs(marched - exact)
    assert err.mean() < m.resolution            # ~2 cm on a 5 cm grid
    assert np.percentile(err, 99) < m.resolution
    assert (err > 0.1).mean() < 0.01           # rare corner skips only


def test_numpy_and_numba_likelihoods_agree():
    m = make_warehouse_map(0.1)
    lid = LidarSpec()
    mdl = BeamModel()
    rng = np.random.default_rng(1)
    poses = m.sample_free(64, rng)
    ang = lid.angles[::8]
    obs = scan_exact(m, poses[0], ang, lid.max_range).astype(np.float32)
    args = (poses, ang, obs, m.dist, f32(m.resolution), f32(0), f32(0), f32(lid.max_range), 256,
            f32(mdl.z_hit), f32(mdl.z_short), f32(mdl.z_max), f32(mdl.z_rand),
            f32(mdl.sigma_hit), f32(mdl.lambda_short))
    a, b = loglik_numpy(*args), loglik_numba(*args)
    np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-2)
    assert np.argmax(a) == 0  # the true pose explains its own scan best
