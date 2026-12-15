"""Test configuration.

Without a GPU, the CUDA kernels are executed by Numba's CUDA *simulator*
(each GPU thread becomes a Python thread). That checks kernel logic,
indexing, shared-memory reductions and atomics on any laptop.

On a machine with an NVIDIA GPU run ``NURULOC_REAL_GPU=1 pytest`` to compile
and test the very same kernels on the hardware.
"""
import os
import sys

if not os.environ.get("NURULOC_REAL_GPU"):
    os.environ.setdefault("NUMBA_ENABLE_CUDASIM", "1")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import warnings  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning, module="numba")

from numba.core.errors import NumbaWarning  # noqa: E402

warnings.filterwarnings("ignore", category=NumbaWarning)
