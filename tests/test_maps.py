import numpy as np
import pytest

from nuruloc.maps import (FREE, OCCUPIED, OccupancyMap, WAREHOUSE_WAYPOINTS, distance_field,
                          load_ros_map, make_warehouse_map, save_ros_map)
from nuruloc.sim import make_trajectory


@pytest.mark.parametrize("shape,seed", [((7, 9), 0), ((23, 17), 1), ((40, 40), 2)])
def test_distance_field_matches_brute_force(shape, seed):
    rng = np.random.default_rng(seed)
    occ = rng.random(shape) < 0.08
    occ[0, 0] = True
    d = distance_field(occ, 0.1)
    oy, ox = np.nonzero(occ)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    brute = np.sqrt(((yy[..., None] - oy) ** 2 + (xx[..., None] - ox) ** 2).min(-1)) * 0.1
    np.testing.assert_allclose(d, brute, atol=1e-5)


def test_warehouse_map_is_sensible():
    m = make_warehouse_map()
    assert m.grid.shape == (320, 480)
    assert 0.05 < (m.grid == OCCUPIED).mean() < 0.25
    rng = np.random.default_rng(0)
    poses = m.sample_free(1000, rng)
    assert m.is_free(poses[:, 0], poses[:, 1]).mean() > 0.97


def test_trajectory_stays_clear_of_obstacles():
    m = make_warehouse_map()
    traj = make_trajectory(WAREHOUSE_WAYPOINTS)
    assert len(traj) > 500
    assert m.clearance(traj[:, 0], traj[:, 1]).min() > 0.2


def test_ros_map_roundtrip(tmp_path):
    g = np.zeros((30, 40), np.uint8)
    g[0, :] = OCCUPIED
    g[10:12, 5:30] = OCCUPIED
    g[25:, 35:] = 2
    m = OccupancyMap(g, 0.05, (-1.0, 2.5))
    save_ros_map(m, str(tmp_path / "map.yaml"))
    m2 = load_ros_map(str(tmp_path / "map.yaml"))
    np.testing.assert_array_equal(m2.grid, m.grid)
    assert m2.resolution == pytest.approx(0.05)
    assert m2.origin == pytest.approx((-1.0, 2.5))
    assert (m2.grid == FREE).sum() == (g == FREE).sum()
