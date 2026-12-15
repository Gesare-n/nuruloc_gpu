"""Compute backends for the particle filter.

Three interchangeable backends share one interface:

=============  ==========================================================
``numpy``      Vectorised NumPy. Readable reference, single-threaded.
``numba-cpu``  The same core math JIT-compiled and run on all CPU cores.
``cuda``       Numba CUDA kernels; particles never leave GPU memory except
               for systematic resampling's prefix sum (P floats).
=============  ==========================================================

Interface (all poses are float32 ``(x, y, theta)``)::

    set_particles(poses)             get_particles() -> (P, 3)
    get_weights() -> (P,)
    predict(rot1, trans, rot2, alphas)
    update(obs, beam_angles, lidar, model, inv_temp) -> (log_mean_lik, ess)
    resample(method, inject_prob)
    estimate() -> (x, y, theta, std_x, std_y, R)   # R: heading concentration
    synchronize()
"""
import math

import numpy as np
from numba import cuda, float32, njit, prange, config as _numba_config

from . import core
from .maps import OccupancyMap

f32 = np.float32

# ---------------------------------------------------------------------------
# Host-side helpers shared by the CPU backends
# ---------------------------------------------------------------------------


def _motion_stds(rot1, trans, rot2, alphas):
    """Noise of the odometry motion model (Probabilistic Robotics, Table 5.6)."""
    a1, a2, a3, a4 = alphas
    s_rot1 = math.sqrt(a1 * rot1 * rot1 + a2 * trans * trans)
    s_trans = math.sqrt(a3 * trans * trans + a4 * (rot1 * rot1 + rot2 * rot2))
    s_rot2 = math.sqrt(a1 * rot2 * rot2 + a2 * trans * trans)
    return s_rot1, s_trans, s_rot2


def systematic_indices(weights, rng):
    """Systematic resampling: one uniform draw, N evenly spaced pointers."""
    n = weights.shape[0]
    c = np.cumsum(weights, dtype=np.float64)
    c /= c[-1]
    pos = (rng.random() + np.arange(n)) / n
    return np.minimum(np.searchsorted(c, pos, side="right"), n - 1)


def _weights_from_log(logw):
    m = float(np.max(logw))
    w = np.exp((logw - m).astype(np.float64))
    s = float(w.sum())
    ess = s * s / float((w * w).sum())
    return (w / s).astype(np.float32), m + math.log(s), ess


# --- NumPy (vectorised) ray marching + beam model ---------------------------
def loglik_numpy(particles, beam_angles, obs, dist, res, ox, oy, max_range,
                 max_iters, zh, zs, zm, zr, sig, lam):
    res, ox, oy, max_range = f32(res), f32(ox), f32(oy), f32(max_range)
    h, w = dist.shape
    shape = (particles.shape[0], beam_angles.shape[0])
    ang = (particles[:, 2:3] + beam_angles[None, :]).ravel()
    c, s = np.cos(ang), np.sin(ang)
    x = np.repeat(particles[:, 0], shape[1])
    y = np.repeat(particles[:, 1], shape[1])
    t = np.zeros(ang.shape, dtype=np.float32)
    r = np.full(ang.shape, max_range, dtype=np.float32)
    idx = np.arange(ang.size)  # rays still marching
    inv_res, half = f32(1.0) / res, f32(0.5) * res
    for _ in range(max_iters):
        if idx.size == 0:
            break
        ti = t[idx]
        px = x[idx] + ti * c[idx]
        py = y[idx] + ti * s[idx]
        ix = np.floor((px - ox) * inv_res).astype(np.int64)
        iy = np.floor((py - oy) * inv_res).astype(np.int64)
        out = (ix < 0) | (iy < 0) | (ix >= w) | (iy >= h)
        d = np.where(out, f32(1.0), dist[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)])
        hit = (~out) & (d <= 0)
        r[idx[hit]] = ti[hit]
        tn = ti + np.maximum(d - res, half)
        t[idx] = tn
        idx = idx[~(out | hit | (tn >= max_range))]
    r = r.reshape(shape)
    zh, zs, zm, zr, sig, lam = (f32(v) for v in (zh, zs, zm, zr, sig, lam))
    z = obs[None, :]
    dz = z - r
    p = zh * np.exp(f32(-0.5) * dz * dz / (sig * sig)) / (sig * f32(2.5066282746310002))
    p = p + np.where(z < r, zs * lam * np.exp(-lam * z), f32(0.0))
    p = p + np.where(z >= max_range, zm, zr / max_range)
    return np.log(p + f32(1e-30)).sum(axis=1, dtype=np.float32)


# --- Numba CPU: the shared core compiled with njit -------------------------
_march_cpu = njit(fastmath=True, cache=True)(core.march_ray)
_logp_cpu = njit(fastmath=True, cache=True)(core.beam_logp)


@njit(parallel=True, fastmath=True, cache=True)
def loglik_numba(particles, beam_angles, obs, dist, res, ox, oy, max_range,
                 max_iters, zh, zs, zm, zr, sig, lam):
    n = particles.shape[0]
    out = np.empty(n, dtype=np.float32)
    for p in prange(n):
        x, y, th = particles[p, 0], particles[p, 1], particles[p, 2]
        acc = f32(0.0)
        for b in range(beam_angles.shape[0]):
            r = _march_cpu(dist, res, ox, oy, x, y, th + beam_angles[b], max_range, max_iters)
            acc += _logp_cpu(obs[b], r, max_range, zh, zs, zm, zr, sig, lam)
        out[p] = acc
    return out


def raycast_numba(particles, beam_angles, omap, max_range, max_iters=256):
    """Expected ranges for every (particle, beam): handy for tests/plots."""
    return _raycast_numba(particles.astype(np.float32), beam_angles.astype(np.float32),
                          omap.dist, f32(omap.resolution), f32(omap.origin[0]),
                          f32(omap.origin[1]), f32(max_range), max_iters)


@njit(parallel=True, fastmath=True, cache=True)
def _raycast_numba(particles, beam_angles, dist, res, ox, oy, max_range, max_iters):
    out = np.empty((particles.shape[0], beam_angles.shape[0]), dtype=np.float32)
    for p in prange(particles.shape[0]):
        for b in range(beam_angles.shape[0]):
            out[p, b] = _march_cpu(dist, res, ox, oy, particles[p, 0], particles[p, 1],
                                   particles[p, 2] + beam_angles[b], max_range, max_iters)
    return out


class HostBackend:
    """Particles live in NumPy arrays; only the likelihood kernel differs."""

    def __init__(self, omap: OccupancyMap, n_particles, seed=0, kind="numba-cpu", max_iters=256):
        self.name = kind
        self.omap = omap
        self.n = int(n_particles)
        self.rng = np.random.default_rng(seed)
        self.max_iters = max_iters
        self._loglik = loglik_numba if kind == "numba-cpu" else loglik_numpy
        self.particles = omap.sample_free(self.n, self.rng)
        self.weights = np.full(self.n, 1.0 / self.n, dtype=np.float32)

    def set_particles(self, poses):
        self.particles = np.array(poses, dtype=np.float32, order="C", copy=True)
        self.n = len(self.particles)
        self.weights = np.full(self.n, 1.0 / self.n, dtype=np.float32)

    def get_particles(self):
        return self.particles.copy()

    def get_weights(self):
        return self.weights.copy()

    def synchronize(self):
        pass

    def predict(self, rot1, trans, rot2, alphas):
        sr1, st, sr2 = _motion_stds(rot1, trans, rot2, alphas)
        n = self.n
        r1 = rot1 - self.rng.normal(0.0, sr1, n)
        tr = trans - self.rng.normal(0.0, st, n)
        r2 = rot2 - self.rng.normal(0.0, sr2, n)
        p = self.particles
        h = p[:, 2] + r1
        p[:, 0] += (tr * np.cos(h)).astype(np.float32)
        p[:, 1] += (tr * np.sin(h)).astype(np.float32)
        p[:, 2] = ((h + r2 + np.pi) % (2 * np.pi) - np.pi).astype(np.float32)

    def loglik(self, obs, beam_angles, lidar, model):
        o = self.omap
        return self._loglik(self.particles, beam_angles.astype(np.float32), obs.astype(np.float32),
                            o.dist, f32(o.resolution), f32(o.origin[0]), f32(o.origin[1]),
                            f32(lidar.max_range), self.max_iters,
                            f32(model.z_hit), f32(model.z_short), f32(model.z_max),
                            f32(model.z_rand), f32(model.sigma_hit), f32(model.lambda_short))

    def update(self, obs, beam_angles, lidar, model, inv_temp):
        ll = self.loglik(obs, beam_angles, lidar, model)
        logw = np.log(np.maximum(self.weights, 1e-38)) + ll * f32(inv_temp)
        self.weights, log_mean, ess = _weights_from_log(logw)
        return log_mean, ess

    def resample(self, method="systematic", inject_prob=0.0):
        if method == "metropolis":
            idx = metropolis_indices(self.weights, self.rng)
        else:
            idx = systematic_indices(self.weights, self.rng)
        self.particles = self.particles[idx]
        if inject_prob > 0:
            k = self.rng.random(self.n) < inject_prob
            if k.any():
                self.particles[k] = self.omap.sample_free(int(k.sum()), self.rng)
        self.weights[:] = 1.0 / self.n

    def estimate(self):
        return weighted_estimate(self.particles, self.weights)


def metropolis_indices(weights, rng, iters=None):
    """Metropolis resampling (Murray, Lee & Jacob, 2016): no prefix sum."""
    n = len(weights)
    iters = iters or metropolis_iters(weights)
    k = np.arange(n)
    for _ in range(iters):
        j = rng.integers(0, n, n)
        acc = rng.random(n) * weights[k] <= weights[j]
        k = np.where(acc, j, k)
    return k


def metropolis_iters(weights, eps=0.01, lo=16, hi=512):
    """Iterations needed for bias < eps (Murray et al. 2016, eq. 3)."""
    beta = float(np.mean(weights) / np.max(weights))
    if beta >= 1.0:
        return lo
    return int(np.clip(math.ceil(math.log(eps) / math.log(1.0 - beta)), lo, hi))


def weighted_estimate(particles, weights):
    w = weights.astype(np.float64) / weights.sum()
    x = float(np.dot(w, particles[:, 0]))
    y = float(np.dot(w, particles[:, 1]))
    c = float(np.dot(w, np.cos(particles[:, 2])))
    s = float(np.dot(w, np.sin(particles[:, 2])))
    sx = math.sqrt(max(0.0, float(np.dot(w, particles[:, 0] ** 2)) - x * x))
    sy = math.sqrt(max(0.0, float(np.dot(w, particles[:, 1] ** 2)) - y * y))
    return x, y, math.atan2(s, c), sx, sy, math.hypot(c, s)


# ---------------------------------------------------------------------------
# CUDA backend
# ---------------------------------------------------------------------------
_cuda_kernels = None
TPB = 128       # threads per block for per-particle kernels
TPB_BEAMS = 64  # threads per block in the fused likelihood kernel


def _build_cuda_kernels():
    """Compile lazily so importing nuruloc never needs a GPU or CUDA toolkit."""
    global _cuda_kernels
    if _cuda_kernels is not None:
        return _cuda_kernels
    from numba.cuda.random import (xoroshiro128p_normal_float32,
                                   xoroshiro128p_uniform_float32)

    march = cuda.jit(device=True, fastmath=True)(core.march_ray)
    logp = cuda.jit(device=True, fastmath=True)(core.beam_logp)
    wrap = cuda.jit(device=True, fastmath=True)(core.wrap_angle)
    ZERO, ONE, HALF = f32(0.0), f32(1.0), f32(0.5)
    PI = f32(math.pi)
    NEG_INF = f32(-3.0e38)

    @cuda.jit(fastmath=True)
    def k_motion(particles, rot1, trans, rot2, s_rot1, s_trans, s_rot2, rng):
        i = cuda.grid(1)
        if i < particles.shape[0]:
            r1 = rot1 - s_rot1 * xoroshiro128p_normal_float32(rng, i)
            tr = trans - s_trans * xoroshiro128p_normal_float32(rng, i)
            r2 = rot2 - s_rot2 * xoroshiro128p_normal_float32(rng, i)
            h = particles[i, 2] + r1
            particles[i, 0] += tr * math.cos(h)
            particles[i, 1] += tr * math.sin(h)
            particles[i, 2] = wrap(h + r2)

    @cuda.jit(fastmath=True)
    def k_loglik(particles, weights, beam_angles, obs, dist, res, ox, oy, max_range,
                 max_iters, zh, zs, zm, zr, sig, lam, inv_temp, logw):
        """One block per particle; threads share its beams, then reduce.

        Fusing ray casting with the sensor model means the P x B matrix of
        expected ranges is never written to memory.
        """
        sm = cuda.shared.array(TPB_BEAMS, float32)
        p = cuda.blockIdx.x
        tid = cuda.threadIdx.x
        x = particles[p, 0]
        y = particles[p, 1]
        th = particles[p, 2]
        acc = ZERO
        b = tid
        while b < beam_angles.shape[0]:
            r = march(dist, res, ox, oy, x, y, th + beam_angles[b], max_range, max_iters)
            acc += logp(obs[b], r, max_range, zh, zs, zm, zr, sig, lam)
            b += TPB_BEAMS
        sm[tid] = acc
        cuda.syncthreads()
        s = TPB_BEAMS // 2
        while s > 0:
            if tid < s:
                sm[tid] += sm[tid + s]
            cuda.syncthreads()
            s //= 2
        if tid == 0:
            wp = weights[p]
            if wp < f32(1e-38):
                wp = f32(1e-38)
            logw[p] = math.log(wp) + sm[0] * inv_temp

    @cuda.jit(fastmath=True)
    def k_raycast(particles, beam_angles, dist, res, ox, oy, max_range, max_iters, out):
        i = cuda.grid(1)
        nb = beam_angles.shape[0]
        if i < particles.shape[0] * nb:
            p = i // nb
            b = i - p * nb
            out[p, b] = march(dist, res, ox, oy, particles[p, 0], particles[p, 1],
                              particles[p, 2] + beam_angles[b], max_range, max_iters)

    @cuda.jit(fastmath=True)
    def k_max(vals, acc):
        sm = cuda.shared.array(TPB, float32)
        i = cuda.grid(1)
        tid = cuda.threadIdx.x
        sm[tid] = vals[i] if i < vals.shape[0] else NEG_INF
        cuda.syncthreads()
        s = TPB // 2
        while s > 0:
            if tid < s and sm[tid + s] > sm[tid]:
                sm[tid] = sm[tid + s]
            cuda.syncthreads()
            s //= 2
        if tid == 0:
            cuda.atomic.max(acc, 0, sm[0])

    @cuda.jit(fastmath=True)
    def k_exp_sum(logw, w, acc):
        """w = exp(logw - max); accumulate sum(w) and sum(w^2) for the ESS."""
        sm1 = cuda.shared.array(TPB, float32)
        sm2 = cuda.shared.array(TPB, float32)
        i = cuda.grid(1)
        tid = cuda.threadIdx.x
        v = ZERO
        if i < logw.shape[0]:
            v = math.exp(logw[i] - acc[0])
            w[i] = v
        sm1[tid] = v
        sm2[tid] = v * v
        cuda.syncthreads()
        s = TPB // 2
        while s > 0:
            if tid < s:
                sm1[tid] += sm1[tid + s]
                sm2[tid] += sm2[tid + s]
            cuda.syncthreads()
            s //= 2
        if tid == 0:
            cuda.atomic.add(acc, 1, sm1[0])
            cuda.atomic.add(acc, 2, sm2[0])

    @cuda.jit(fastmath=True)
    def k_scale(w, acc):
        i = cuda.grid(1)
        if i < w.shape[0]:
            w[i] = w[i] / acc[1]

    @cuda.jit(fastmath=True)
    def k_fill(w, val):
        i = cuda.grid(1)
        if i < w.shape[0]:
            w[i] = val

    @cuda.jit(fastmath=True)
    def k_metropolis(w, idx, iters, rng):
        i = cuda.grid(1)
        n = w.shape[0]
        if i < n:
            k = i
            for _ in range(iters):
                j = int(xoroshiro128p_uniform_float32(rng, i) * n)
                if j >= n:
                    j = n - 1
                u = xoroshiro128p_uniform_float32(rng, i)
                if u * w[k] <= w[j]:
                    k = j
            idx[i] = k

    @cuda.jit(fastmath=True)
    def k_gather(src, dst, idx, inject_prob, free_xy, res, rng):
        """Copy resampled particles; optionally inject random ones (Augmented MCL)."""
        i = cuda.grid(1)
        if i < dst.shape[0]:
            k = idx[i]
            dst[i, 0] = src[k, 0]
            dst[i, 1] = src[k, 1]
            dst[i, 2] = src[k, 2]
            if inject_prob > ZERO:
                if xoroshiro128p_uniform_float32(rng, i) < inject_prob:
                    nf = free_xy.shape[0]
                    c = int(xoroshiro128p_uniform_float32(rng, i) * nf)
                    if c >= nf:
                        c = nf - 1
                    dst[i, 0] = free_xy[c, 0] + (xoroshiro128p_uniform_float32(rng, i) - HALF) * res
                    dst[i, 1] = free_xy[c, 1] + (xoroshiro128p_uniform_float32(rng, i) - HALF) * res
                    dst[i, 2] = (xoroshiro128p_uniform_float32(rng, i) * f32(2.0) - ONE) * PI

    @cuda.jit(fastmath=True)
    def k_estimate(particles, w, acc):
        """Weighted sums of x, y, cos, sin, x^2, y^2 (block reduce + atomics)."""
        sm = cuda.shared.array((6, TPB), float32)
        i = cuda.grid(1)
        tid = cuda.threadIdx.x
        for j in range(6):
            sm[j, tid] = ZERO
        if i < particles.shape[0]:
            wi = w[i]
            x = particles[i, 0]
            y = particles[i, 1]
            sm[0, tid] = wi * x
            sm[1, tid] = wi * y
            sm[2, tid] = wi * math.cos(particles[i, 2])
            sm[3, tid] = wi * math.sin(particles[i, 2])
            sm[4, tid] = wi * x * x
            sm[5, tid] = wi * y * y
        cuda.syncthreads()
        s = TPB // 2
        while s > 0:
            if tid < s:
                for j in range(6):
                    sm[j, tid] += sm[j, tid + s]
            cuda.syncthreads()
            s //= 2
        if tid == 0:
            for j in range(6):
                cuda.atomic.add(acc, j, sm[j, 0])

    _cuda_kernels = dict(motion=k_motion, loglik=k_loglik, raycast=k_raycast, max=k_max,
                         exp_sum=k_exp_sum, scale=k_scale, fill=k_fill,
                         metropolis=k_metropolis, gather=k_gather, estimate=k_estimate)
    return _cuda_kernels


class CudaBackend:
    """Everything stays on the GPU; see the module docstring."""

    name = "cuda"

    def __init__(self, omap: OccupancyMap, n_particles, seed=0, max_iters=256):
        from numba import cuda
        from numba.cuda.random import create_xoroshiro128p_states
        self.cuda = cuda
        self.k = _build_cuda_kernels()
        self.omap = omap
        self.max_iters = max_iters
        self.seed = seed
        self.host_rng = np.random.default_rng(seed + 1)
        self.d_dist = cuda.to_device(omap.dist)
        self.d_free = cuda.to_device(omap.free_xy)
        self._create_states = create_xoroshiro128p_states
        self._alloc(int(n_particles))
        self.set_particles(omap.sample_free(self.n, self.host_rng))

    def _alloc(self, n):
        cuda = self.cuda
        self.n = n
        self.blocks = (n + TPB - 1) // TPB
        self.d_p = cuda.device_array((n, 3), dtype=np.float32)
        self.d_tmp = cuda.device_array((n, 3), dtype=np.float32)
        self.d_w = cuda.device_array(n, dtype=np.float32)
        self.d_logw = cuda.device_array(n, dtype=np.float32)
        self.d_idx = cuda.device_array(n, dtype=np.int32)
        self.rng = self._create_states(n, seed=self.seed)

    def _launch(self, name, blocks=None, tpb=TPB):
        return self.k[name][blocks or self.blocks, tpb]

    def set_particles(self, poses):
        poses = np.ascontiguousarray(poses, dtype=np.float32)
        if len(poses) != self.n:
            self._alloc(len(poses))
        self.d_p.copy_to_device(poses)
        self._launch("fill")(self.d_w, f32(1.0 / self.n))

    def get_particles(self):
        return self.d_p.copy_to_host()

    def get_weights(self):
        return self.d_w.copy_to_host()

    def synchronize(self):
        self.cuda.synchronize()

    def predict(self, rot1, trans, rot2, alphas):
        sr1, st, sr2 = _motion_stds(rot1, trans, rot2, alphas)
        self._launch("motion")(self.d_p, f32(rot1), f32(trans), f32(rot2),
                               f32(sr1), f32(st), f32(sr2), self.rng)

    def raycast(self, beam_angles, max_range):
        o = self.omap
        d_ang = self.cuda.to_device(np.ascontiguousarray(beam_angles, dtype=np.float32))
        out = self.cuda.device_array((self.n, len(beam_angles)), dtype=np.float32)
        total = self.n * len(beam_angles)
        self.k["raycast"][(total + TPB - 1) // TPB, TPB](
            self.d_p, d_ang, self.d_dist, f32(o.resolution), f32(o.origin[0]),
            f32(o.origin[1]), f32(max_range), self.max_iters, out)
        return out.copy_to_host()

    def update(self, obs, beam_angles, lidar, model, inv_temp):
        cuda, o = self.cuda, self.omap
        d_ang = cuda.to_device(np.ascontiguousarray(beam_angles, dtype=np.float32))
        d_obs = cuda.to_device(np.ascontiguousarray(obs, dtype=np.float32))
        self.k["loglik"][self.n, TPB_BEAMS](
            self.d_p, self.d_w, d_ang, d_obs, self.d_dist, f32(o.resolution),
            f32(o.origin[0]), f32(o.origin[1]), f32(lidar.max_range), self.max_iters,
            f32(model.z_hit), f32(model.z_short), f32(model.z_max), f32(model.z_rand),
            f32(model.sigma_hit), f32(model.lambda_short), f32(inv_temp), self.d_logw)
        d_acc = cuda.to_device(np.array([-3.0e38, 0.0, 0.0], dtype=np.float32))
        self._launch("max")(self.d_logw, d_acc)
        self._launch("exp_sum")(self.d_logw, self.d_w, d_acc)
        self._launch("scale")(self.d_w, d_acc)
        m, s, s2 = (float(v) for v in d_acc.copy_to_host())
        self._last_wmax = 1.0 / s  # max normalised weight
        return m + math.log(s), s * s / s2

    def resample(self, method="systematic", inject_prob=0.0):
        if method == "metropolis":
            w = None
            beta = (1.0 / self.n) / getattr(self, "_last_wmax", 1.0 / self.n)
            iters = 16 if beta >= 1.0 else int(np.clip(
                math.ceil(math.log(0.01) / math.log(1.0 - beta)), 16, 512))
            self._launch("metropolis")(self.d_w, self.d_idx, iters, self.rng)
        else:
            w = self.d_w.copy_to_host()
            self.d_idx.copy_to_device(systematic_indices(w, self.host_rng).astype(np.int32))
        o = self.omap
        self._launch("gather")(self.d_p, self.d_tmp, self.d_idx, f32(inject_prob),
                               self.d_free, f32(o.resolution), self.rng)
        self.d_p, self.d_tmp = self.d_tmp, self.d_p
        self._launch("fill")(self.d_w, f32(1.0 / self.n))

    def estimate(self):
        d_acc = self.cuda.to_device(np.zeros(6, dtype=np.float32))
        self._launch("estimate")(self.d_p, self.d_w, d_acc)
        sx, sy, sc, ss, sxx, syy = (float(v) for v in d_acc.copy_to_host())
        return (sx, sy, math.atan2(ss, sc), math.sqrt(max(0.0, sxx - sx * sx)),
                math.sqrt(max(0.0, syy - sy * sy)), math.hypot(sc, ss))


# ---------------------------------------------------------------------------
def cuda_available(allow_simulator=False):
    try:
        from numba import cuda
        if _numba_config.ENABLE_CUDASIM:
            return allow_simulator
        return cuda.is_available()
    except Exception:  # pragma: no cover - depends on the machine
        return False


def available_backends():
    names = ["numpy", "numba-cpu"]
    if cuda_available():
        names.append("cuda")
    return names


def get_backend(name, omap, n_particles, seed=0, max_iters=256):
    if name == "auto":
        name = "cuda" if cuda_available() else "numba-cpu"
    if name in ("numpy", "numba-cpu"):
        return HostBackend(omap, n_particles, seed=seed, kind=name, max_iters=max_iters)
    if name == "cuda":
        if not cuda_available(allow_simulator=True):
            raise RuntimeError("CUDA backend requested but no CUDA GPU is available "
                               "(try the Colab notebook, or backend='numba-cpu').")
        return CudaBackend(omap, n_particles, seed=seed, max_iters=max_iters)
    raise ValueError(f"unknown backend {name!r}")
