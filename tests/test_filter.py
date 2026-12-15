import numpy as np
import pytest

from nuruloc import LidarSpec, MCLParams, ParticleFilter, WAREHOUSE_WAYPOINTS, make_warehouse_map
from nuruloc.sim import make_trajectory, noisy_odometry, simulate_scan


@pytest.fixture(scope="module")
def world():
    m = make_warehouse_map()
    rng = np.random.default_rng(1)
    traj = make_trajectory(WAREHOUSE_WAYPOINTS)
    odom = noisy_odometry(traj, rng)
    return m, LidarSpec(), traj, odom, rng


def _run(pf, m, lid, traj, odom, rng, steps):
    errs = []
    for k in range(1, steps):
        est = pf.step(odom[k - 1], odom[k], simulate_scan(m, traj[k], lid, rng))
        errs.append(np.hypot(est[0] - traj[k, 0], est[1] - traj[k, 1]))
    return np.array(errs)


@pytest.mark.parametrize("backend", ["numpy", "numba-cpu"])
def test_tracking_from_a_known_start(world, backend):
    m, lid, traj, odom, rng = world
    pf = ParticleFilter(m, lid, 500, backend=backend, seed=0)
    pf.init_pose(traj[0], std=(0.2, 0.2, 0.1))
    errs = _run(pf, m, lid, traj, odom, rng, 200)
    assert errs[20:].mean() < 0.1
    assert errs[20:].max() < 0.4


def test_global_localization_converges(world):
    m, lid, traj, odom, rng = world
    pf = ParticleFilter(m, lid, 8000, backend="numba-cpu", seed=4)
    pf.init_global()
    errs = _run(pf, m, lid, traj, odom, rng, 220)
    assert errs[-40:].max() < 0.3, f"did not converge: {errs[-40:]}"


def test_kidnapped_robot_recovers(world):
    """Teleport the robot; random-particle injection must find it again."""
    m, lid, traj, odom, rng = world
    pf = ParticleFilter(m, lid, 8000, backend="numba-cpu", seed=5,
                        params=MCLParams(max_inject=0.1))
    pf.init_pose(traj[300], std=(0.1, 0.1, 0.05))  # robot is really at traj[0] onwards
    errs = _run(pf, m, lid, traj, odom, rng, 400)
    assert errs[:5].min() > 2.0            # starts badly wrong
    assert errs[-40:].max() < 0.3          # and recovers
