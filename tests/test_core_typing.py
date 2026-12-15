"""Guard against accidental float64 in the shared core.

GPUs run FP64 at a fraction of FP32 speed (1/32 on a T4). The same typing
rules apply to njit and cuda.jit, so the typed IR from the CPU compile tells
us whether the GPU kernels will stay in single precision.
"""
import io

import numpy as np
import pytest
from numba import njit

from nuruloc import core

f32 = np.float32
CASES = [
    (core.march_ray, (np.zeros((4, 4), np.float32), f32(0.05), f32(0), f32(0), f32(1),
                      f32(1), f32(0.3), f32(12), 256)),
    (core.beam_logp, tuple(f32(v) for v in (1, 1.1, 12, 0.8, 0.05, 0.05, 0.1, 0.1, 0.1))),
    (core.wrap_angle, (f32(4.0),)),
]


@pytest.mark.parametrize("fn,args", CASES, ids=[c[0].__name__ for c in CASES])
def test_core_is_float32_only(fn, args):
    jitted = njit(fn)
    out = jitted(*args)
    assert isinstance(out, (np.float32, float))
    buf = io.StringIO()
    jitted.inspect_types(file=buf)
    offending = [ln for ln in buf.getvalue().splitlines() if "::" in ln and "float64" in ln]
    assert not offending, "float64 leaked into the core:\n" + "\n".join(offending[:5])
