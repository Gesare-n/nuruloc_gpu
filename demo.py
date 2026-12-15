"""End-to-end demo: global localization + kidnapped-robot recovery.

A simulated robot with an RPLIDAR-A1-like sensor tours a 24 m x 16 m
lab/warehouse/office map. The filter starts with no idea where it is
(particles everywhere). Halfway through, the robot is "kidnapped":
teleported to a different place without the filter being told.

    python demo.py                              # fastest available backend
    python demo.py --backend cuda --particles 100000 --gif
Outputs go to results/.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nuruloc import (LidarSpec, MCLParams, ParticleFilter, WAREHOUSE_WAYPOINTS,  # noqa: E402
                     make_warehouse_map)
from nuruloc.sim import make_trajectory, noisy_odometry, simulate_scan, wrap  # noqa: E402


def build_run(seed, kidnap_at):
    """True poses, odometry and the step where the kidnapping happens."""
    rng = np.random.default_rng(seed)
    tour = make_trajectory(WAREHOUSE_WAYPOINTS)
    if not kidnap_at:
        return tour, noisy_odometry(tour, rng), rng
    # Teleport: after `kidnap_at` steps the robot is put back at the start of
    # the tour. Odometry cannot see a kidnapping, so it continues smoothly.
    part1, part2 = tour[:kidnap_at], tour[:len(tour) - kidnap_at + 1]
    o1, o2 = noisy_odometry(part1, rng), noisy_odometry(part2, rng)
    x0, y0, t0 = o1[-1]
    c, s = np.cos(t0), np.sin(t0)
    o2 = np.column_stack([x0 + c * o2[:, 0] - s * o2[:, 1], y0 + s * o2[:, 0] + c * o2[:, 1],
                          wrap(t0 + o2[:, 2])])
    traj = np.vstack([part1, part2[1:]])
    odom = np.vstack([o1, o2[1:]])
    return traj, odom, rng


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--particles", type=int, default=20000)
    ap.add_argument("--steps", type=int, default=0, help="0 = whole run")
    ap.add_argument("--kidnap-at", type=int, default=600, help="0 disables kidnapping")
    ap.add_argument("--gif", action="store_true", help="also write an animated GIF (slow)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    args = ap.parse_args()

    m = make_warehouse_map()
    lid = LidarSpec()
    traj, odom, rng = build_run(args.seed, args.kidnap_at)
    steps = args.steps or len(traj)
    pf = ParticleFilter(m, lid, args.particles, backend=args.backend, seed=args.seed,
                        params=MCLParams(max_inject=0.1))
    print(f"backend={pf.backend.name} particles={pf.n_particles} steps={steps}")
    pf.init_global()

    snap_at = {1, 150, args.kidnap_at + 3 if args.kidnap_at else -1, steps - 1}
    snaps, frames, est_hist, err, herr = {0: pf.particles()}, [], [], [], []
    t0 = time.perf_counter()
    for k in range(1, steps):
        scan = simulate_scan(m, traj[k], lid, rng)
        est = pf.step(odom[k - 1], odom[k], scan)
        est_hist.append(est[:3])
        err.append(float(np.hypot(est[0] - traj[k, 0], est[1] - traj[k, 1])))
        herr.append(float(abs(wrap(est[2] - traj[k, 2]))))
        if k in snap_at:
            snaps[k] = pf.particles()
        if args.gif and k % 6 == 0:
            frames.append((k, pf.particles()[:: max(1, pf.n_particles // 4000)]))
        if k % 100 == 0:
            print(f"step {k:5d}  position error {err[-1]:6.3f} m  heading error "
                  f"{np.degrees(herr[-1]):6.2f} deg  ESS {pf.last_ess:9.0f}", flush=True)
    wall = time.perf_counter() - t0
    err, herr, est_hist = np.array(err), np.array(herr), np.array(est_hist)

    def first_converged(e, start=0, tol=0.25, hold=20):
        for i in range(start, len(e) - hold):
            if np.all(e[i:i + hold] < tol):
                return i
        return None

    c1 = first_converged(err)
    end1 = (args.kidnap_at - 1) if args.kidnap_at else len(err)
    c2 = first_converged(err, args.kidnap_at) if args.kidnap_at else None
    upd = np.array(pf.timings["update"]) * 1e3
    lines = [
        f"backend: {pf.backend.name}, particles: {pf.n_particles}, steps: {steps - 1}",
        f"global localization converged after {c1} steps ({(c1 or 0) * 0.1:.1f} s of robot time)",
        f"tracking error after convergence: mean {err[c1 + 20:end1].mean() * 100:.1f} cm, "
        f"max {err[c1 + 20:end1].max() * 100:.1f} cm, heading mean "
        f"{np.degrees(herr[c1 + 20:end1].mean()):.2f} deg" if c1 is not None else "did not converge",
    ]
    if args.kidnap_at:
        lines.append(f"kidnapped at step {args.kidnap_at}; recovered after "
                     f"{(c2 - args.kidnap_at) if c2 else 'n/a'} steps")
    lines.append(f"sensor update time: median {np.median(upd):.2f} ms "
                 f"({len(upd)} updates); wall time {wall:.1f} s")
    summary = "\n".join(lines)
    print(summary)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"demo_summary_{pf.backend.name}.txt"), "w") as fh:
        fh.write(summary + "\n")
    np.savez_compressed(os.path.join(args.out, f"demo_run_{pf.backend.name}.npz"),
                        truth=traj[1:steps], estimate=est_hist, pos_err=err, head_err=herr)
    make_figures(m, traj[:steps], est_hist, err, herr, snaps, args, pf.backend.name, frames)


def make_figures(m, traj, est, err, herr, snaps, args, name, frames):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = sorted(snaps)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.4))
    titles = {0: "start: no idea", 1: "after 1st scan", 150: "15 s",
              args.kidnap_at + 3: "just kidnapped"}
    for ax, k in zip(np.atleast_1d(axes), keys):
        ax.imshow(m.grid == 1, origin="lower", extent=m.extent, cmap="gray_r", interpolation="nearest")
        p = snaps[k][:: max(1, len(snaps[k]) // 5000)]
        ax.scatter(p[:, 0], p[:, 1], s=1.5, c="tab:orange", alpha=0.6, linewidths=0)
        ax.plot(traj[k, 0], traj[k, 1], "o", ms=9, mfc="none", mec="tab:blue", mew=2)
        e = f", error {err[k - 1]:.2f} m" if k > 0 else ""
        ax.set_title(f"step {k} ({titles.get(k, 'end')}){e}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Particle cloud (orange) vs true robot (blue)  [{name}]")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"demo_snapshots_{name}.png"), dpi=110)

    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    t = np.arange(len(err)) * 0.1
    ax[0].semilogy(t, np.maximum(err, 1e-3)); ax[0].set_ylabel("position error (m)")
    ax[1].semilogy(t, np.maximum(np.degrees(herr), 1e-2)); ax[1].set_ylabel("heading error (deg)")
    ax[1].set_xlabel("robot time (s)")
    for a in ax:
        a.grid(True, which="both", alpha=0.3)
        if args.kidnap_at:
            a.axvline(args.kidnap_at * 0.1, color="r", ls="--", lw=1)
    ax[0].set_title("Localization error (red line: robot kidnapped)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"demo_error_{name}.png"), dpi=110)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.imshow(m.grid == 1, origin="lower", extent=m.extent, cmap="gray_r", interpolation="nearest")
    ax.plot(traj[:, 0], traj[:, 1], "-", color="tab:blue", lw=1.5, label="truth")
    good = err < 0.5
    ax.plot(np.where(good, est[:, 0], np.nan), np.where(good, est[:, 1], np.nan), "--",
            color="tab:red", lw=1, label="NuruLoc estimate (when < 0.5 m)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Trajectory: truth vs estimate")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"demo_trajectory_{name}.png"), dpi=110)
    plt.close("all")

    if frames:
        from matplotlib.animation import FuncAnimation, PillowWriter
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        ax.imshow(m.grid == 1, origin="lower", extent=m.extent, cmap="gray_r", interpolation="nearest")
        sc = ax.scatter([], [], s=1.5, c="tab:orange", linewidths=0)
        (rob,) = ax.plot([], [], "o", ms=7, mfc="none", mec="tab:blue", mew=2)
        ttl = ax.set_title("")
        ax.set_xticks([]); ax.set_yticks([])

        def draw(i):
            k, p = frames[i]
            sc.set_offsets(p[:, :2])
            rob.set_data([traj[k, 0]], [traj[k, 1]])
            ttl.set_text(f"NuruLoc [{name}]  t = {k * 0.1:5.1f} s   error {err[k - 1]:.2f} m")
            return sc, rob, ttl

        anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
        anim.save(os.path.join(args.out, f"demo_{name}.gif"), writer=PillowWriter(fps=15))
        plt.close(fig)
    print("figures written to", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
