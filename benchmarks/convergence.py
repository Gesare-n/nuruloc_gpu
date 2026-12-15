"""Experiment: how many particles does reliable global localization need?

For each particle count, run several independent trials that start with no
pose information (particles over the whole map) and *without* random-particle
injection, so the filter must find the robot from its initial cloud alone.
A trial succeeds if the position error stays below 0.3 m for the last 30
steps. It tests whether more particles make global localization more reliable;
large particle counts and many trials are only practical on the GPU.

    python benchmarks/convergence.py --backend numba-cpu --particles 2000 5000 10000 20000
    python benchmarks/convergence.py --backend cuda --particles 5000 20000 50000 100000 200000
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nuruloc import LidarSpec, MCLParams, ParticleFilter, WAREHOUSE_WAYPOINTS, make_warehouse_map  # noqa: E402
from nuruloc.sim import make_trajectory, noisy_odometry, simulate_scan  # noqa: E402


def trial(m, lid, traj, n, backend, seed, steps):
    rng = np.random.default_rng(1000 + seed)
    odom = noisy_odometry(traj, rng)
    pf = ParticleFilter(m, lid, n, backend=backend, seed=seed, params=MCLParams(augment=False))
    pf.init_global()
    errs = []
    t0 = time.perf_counter()
    for k in range(1, steps):
        est = pf.step(odom[k - 1], odom[k], simulate_scan(m, traj[k], lid, rng))
        errs.append(np.hypot(est[0] - traj[k, 0], est[1] - traj[k, 1]))
    errs = np.array(errs)
    ok = bool(np.all(errs[-30:] < 0.3))
    conv = next((i for i in range(len(errs) - 30) if np.all(errs[i:] < 0.3)), None)
    return ok, conv, float(np.median(pf.timings["update"]) * 1e3), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--particles", nargs="+", type=int, default=[2000, 5000, 10000, 20000])
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    args = ap.parse_args()

    m, lid = make_warehouse_map(), LidarSpec()
    full = make_trajectory(WAREHOUSE_WAYPOINTS)
    rows = []
    for n in args.particles:
        res = []
        for s in range(args.trials):
            # each trial starts somewhere different along the tour
            start = (s * 137) % (len(full) - args.steps)
            res.append(trial(m, lid, full[start:start + args.steps], n, args.backend, s, args.steps))
        succ = [r[0] for r in res]
        convs = [r[1] for r in res if r[1] is not None]
        row = dict(backend=args.backend, particles=n, trials=args.trials,
                   success_rate=round(float(np.mean(succ)), 3),
                   median_steps_to_converge=(int(np.median(convs)) if convs else ""),
                   update_ms=round(float(np.median([r[2] for r in res])), 2))
        rows.append(row)
        print(row, flush=True)

    os.makedirs(args.out, exist_ok=True)
    tag = "gpu" if args.backend == "cuda" else "cpu"
    path = os.path.join(args.out, f"convergence_{tag}.csv")
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("wrote", path)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.semilogx([r["particles"] for r in rows], [100 * r["success_rate"] for r in rows], "o-")
        ax.set(xlabel="particles", ylabel="global localization success (%)", ylim=(-5, 105),
               title=f"Success vs particle count ({args.trials} trials each, no injection)")
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"convergence_{tag}.png"), dpi=120)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
