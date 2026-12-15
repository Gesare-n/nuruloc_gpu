"""Benchmark the filter's hot path on every available backend.

Measures, for each particle count:
  * update  : fused ray casting + beam model + weight normalisation
  * step    : predict + update + resample (one full filter iteration)
and reports milliseconds and rays per second.

Usage:
    python benchmarks/bench.py                       # all available backends
    python benchmarks/bench.py --backends cuda numba-cpu --particles 1000 10000 100000
"""
import argparse
import csv
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nuruloc import BeamModel, LidarSpec, available_backends, get_backend, make_warehouse_map  # noqa: E402
from nuruloc.sim import scan_exact  # noqa: E402

NUMPY_MAX_PARTICLES = 16_000  # the pure-NumPy baseline gets very slow beyond this


def device_name(backend):
    if backend == "cuda":
        from numba import cuda
        return cuda.get_current_device().name.decode() if isinstance(
            cuda.get_current_device().name, bytes) else str(cuda.get_current_device().name)
    return f"{platform.processor() or platform.machine()} ({os.cpu_count()} threads)"


def time_it(fn, sync, reps):
    fn()
    sync()  # warm-up (JIT compile) excluded
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backends", nargs="+", default=None)
    ap.add_argument("--particles", nargs="+", type=int, default=[1000, 4000, 16000, 64000])
    ap.add_argument("--beams", type=int, default=90, help="beams used per scan (of 360)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--plot-only", metavar="CSV", help="just redraw the figure from a CSV")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    args = ap.parse_args()
    if args.plot_only:
        with open(args.plot_only) as fh:
            rows = [dict(r, particles=int(r["particles"]), update_ms=float(r["update_ms"]),
                         hz=float(r["hz"])) for r in csv.DictReader(fh)]
        plot(rows, os.path.splitext(args.plot_only)[0] + ".png")
        return

    backends = args.backends or available_backends()
    m = make_warehouse_map()
    lid = LidarSpec()
    model = BeamModel()
    ang = np.ascontiguousarray(lid.angles[:: max(1, lid.n_beams // args.beams)])
    rng = np.random.default_rng(0)
    true_pose = np.array([4.0, 4.0, 0.3])
    obs = scan_exact(m, true_pose, ang, lid.max_range).astype(np.float32)

    rows = []
    for name in backends:
        for n in args.particles:
            if name == "numpy" and n > NUMPY_MAX_PARTICLES:
                continue
            be = get_backend(name, m, n, seed=0)
            be.set_particles(m.sample_free(n, rng))

            def upd():
                be.update(obs, ang, lid, model, 1 / 6)

            def step():
                be.predict(0.02, 0.05, -0.01, (0.05, 0.02, 0.05, 0.02))
                be.update(obs, ang, lid, model, 1 / 6)
                be.resample("systematic", 0.0)

            t_upd = time_it(upd, be.synchronize, args.reps)
            t_step = time_it(step, be.synchronize, args.reps)
            rays = n * len(ang)
            row = dict(backend=name, device=device_name(name), particles=n, beams=len(ang),
                       update_ms=round(t_upd * 1e3, 3), step_ms=round(t_step * 1e3, 3),
                       mrays_per_s=round(rays / t_upd / 1e6, 2), hz=round(1.0 / t_step, 1))
            rows.append(row)
            print(f"{name:>10} | {n:>7} particles | update {row['update_ms']:9.2f} ms | "
                  f"step {row['step_ms']:9.2f} ms | {row['mrays_per_s']:8.2f} Mrays/s | "
                  f"{row['hz']:7.1f} Hz", flush=True)

    os.makedirs(args.out, exist_ok=True)
    tag = "gpu" if "cuda" in backends else "cpu"
    path = os.path.join(args.out, f"benchmark_{tag}.csv")
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("wrote", path)
    plot(rows, os.path.join(args.out, f"benchmark_{tag}.png"))


def plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name in dict.fromkeys(r["backend"] for r in rows):
        rs = [r for r in rows if r["backend"] == name]
        n = [r["particles"] for r in rs]
        ax[0].loglog(n, [r["update_ms"] for r in rs], "o-", label=name)
        ax[1].loglog(n, [r["hz"] for r in rs], "o-", label=name)
    ax[0].set(xlabel="particles", ylabel="sensor update (ms, lower is better)",
              title="Ray casting + beam model")
    ax[1].set(xlabel="particles", ylabel="filter rate (Hz, higher is better)",
              title="Full filter step")
    ax[1].axhline(10, color="gray", ls="--", lw=1)
    ax[1].text(ax[1].get_xlim()[0], 10.5, " 10 Hz: typical LiDAR scan rate", color="gray", fontsize=8)
    for a in ax:
        a.grid(True, which="both", alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print("wrote", path)


if __name__ == "__main__":
    main()
