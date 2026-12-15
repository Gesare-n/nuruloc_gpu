"""CUDA kernels vs the CPU reference.

Runs in Numba's CUDA simulator by default (small sizes, it is slow) and on
a real GPU with NURULOC_REAL_GPU=1, where it also uses bigger sizes.
"""
import os

import numpy as np
import pytest

from nuruloc.backends import CudaBackend, HostBackend, cuda_available, raycast_numba
from nuruloc.maps import make_warehouse_map
from nuruloc.sensor import BeamModel, LidarSpec
from nuruloc.sim import scan_exact

REAL = bool(os.environ.get("NURULOC_REAL_GPU"))
P = 512 if REAL else 6
STRIDE = 4 if REAL else 30

pytestmark = pytest.mark.skipif(not cuda_available(allow_simulator=True),
                                reason="no CUDA device or simulator")


@pytest.fixture(scope="module")
def setup():
    m = make_warehouse_map(0.1)
    lid = LidarSpec()
    rng = np.random.default_rng(0)
    poses = m.sample_free(P, rng)
    ang = np.ascontiguousarray(lid.angles[::STRIDE])
    obs = scan_exact(m, poses[0], ang, lid.max_range).astype(np.float32)
    return m, lid, poses, ang, obs


def _pair(m, poses):
    cb = CudaBackend(m, len(poses), seed=3)
    cb.set_particles(poses)
    hb = HostBackend(m, len(poses), seed=3, kind="numba-cpu")
    hb.set_particles(poses)
    return cb, hb


def test_raycast_kernel_matches_cpu(setup):
    m, lid, poses, ang, _ = setup
    cb, _ = _pair(m, poses)
    np.testing.assert_allclose(cb.raycast(ang, lid.max_range),
                               raycast_numba(poses, ang, m, lid.max_range), atol=1e-3)


def test_fused_likelihood_and_weights_match_cpu(setup):
    m, lid, poses, ang, obs = setup
    cb, hb = _pair(m, poses)
    lm_g, ess_g = cb.update(obs, ang, lid, BeamModel(), 1 / 6)
    lm_c, ess_c = hb.update(obs, ang, lid, BeamModel(), 1 / 6)
    assert lm_g == pytest.approx(lm_c, rel=1e-3, abs=1e-3)
    assert ess_g == pytest.approx(ess_c, rel=1e-3)
    wg = cb.get_weights()
    np.testing.assert_allclose(wg, hb.get_weights(), rtol=1e-3, atol=1e-6)
    assert wg.sum() == pytest.approx(1.0, abs=1e-4)
    np.testing.assert_allclose(cb.estimate(), hb.estimate(), rtol=1e-3, atol=1e-3)


def test_noise_free_motion_matches_cpu(setup):
    m, _, poses, _, _ = setup
    cb, hb = _pair(m, poses)
    for back in (cb, hb):
        back.predict(0.2, 0.5, -0.1, (0.0, 0.0, 0.0, 0.0))
    np.testing.assert_allclose(cb.get_particles(), hb.get_particles(), atol=1e-5)


def test_motion_noise_statistics():
    if not REAL:
        pytest.skip("needs many particles; run on a real GPU")
    m = make_warehouse_map(0.1)
    cb = CudaBackend(m, 20000, seed=1)
    cb.set_particles(np.zeros((20000, 3), np.float32))
    cb.predict(0.0, 1.0, 0.0, (0.0, 0.0, 0.01, 0.0))  # trans std = 0.1
    x = cb.get_particles()[:, 0]
    assert x.mean() == pytest.approx(1.0, abs=0.01)
    assert x.std() == pytest.approx(0.1, rel=0.05)


@pytest.mark.parametrize("method", ["systematic", "metropolis"])
def test_resampling_collapses_onto_the_dominant_particle(setup, method):
    m, lid, poses, ang, obs = setup
    cb, _ = _pair(m, poses)
    cb.update(obs, ang, lid, BeamModel(), 1.0)  # untempered: particle 0 dominates
    assert cb.get_weights()[0] > 0.999
    cb.resample(method, 0.0)
    p = cb.get_particles()
    assert np.mean(np.all(p == poses[0], axis=1)) > 0.99
    np.testing.assert_allclose(cb.get_weights(), 1.0 / len(poses))


def test_injection_places_particles_in_free_space(setup):
    m, _, poses, _, _ = setup
    cb, _ = _pair(m, poses)
    cb.resample("systematic", 1.0)
    p = cb.get_particles()
    assert m.is_free(p[:, 0], p[:, 1]).mean() > 0.8
    assert np.all(np.abs(p[:, 2]) <= np.pi + 1e-5)
