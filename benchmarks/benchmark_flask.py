"""FLASK-RRTConnect against geometric pRRTC on the Panda MotionBenchMaker problems (pyroffi's
problems.pkl), as the FLASK paper's Table II. Every trajectory is checked by sampling it: collisions (the
planner's binary check at 1 kHz; '>1mm': still in contact with the world shrunk by 1 mm) and the position, velocity and acceleration limits.

The geometric path is timed to follow it exactly: at rest at every corner, trapezoidal speed on every
segment, under the same limits.

    python benchmarks/benchmark_flask.py [--per-env 100] [--rho RHO] [--range 1.0] [--shortcut 3]
"""

from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
from pyroffi.collision._obstacles import create_collision_environment

import benchmark_constrained as B
from prrax.jax import flask_plan, prrtc_plan
from prrax.jax.prrtc import config_in_collision
from prrax.jax.utils import build_prrtc_collision_context, world_obstacles_to_exact

VMAX = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])   # Franka's joint limits
AMAX = np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0])


def stop_and_go(path) -> float:
    d = np.abs(np.diff(np.asarray(path, float), axis=0))
    d = d[d.max(1) > 1e-6]
    with np.errstate(divide="ignore"):
        v, a = (VMAX / d).min(1), (AMAX / d).min(1)      # speed and acceleration of the segment parameter
    return float(np.where(v * v >= a, 2 / np.sqrt(a), 1 / v + v / a).sum())


def shrunk(ctx, m: float) -> dict:
    """The world with every box and capsule ``m`` smaller all round."""
    return {**ctx, "world_boxes": ctx["world_boxes"] - np.r_[np.zeros(12), np.full(3, m)].astype(np.float32),
            "world_capsules": ctx["world_capsules"] - np.r_[np.zeros(6), m].astype(np.float32)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-env", type=int, default=100)
    ap.add_argument("--rho", type=float, default=None)
    ap.add_argument("--range", type=float, default=1.0)
    ap.add_argument("--shortcut", type=int, default=3)
    ap.add_argument("--max-iterations", type=int, default=200_000)
    args = ap.parse_args()

    robot, coll = B.load_panda()
    base = build_prrtc_collision_context(robot, coll, [])
    lo, hi = (np.asarray(x, np.float32) for x in (robot.joints.lower_limits, robot.joints.upper_limits))
    problems = pickle.loads((B.PANDA / "problems.pkl").read_bytes())["problems"]
    geo = dict(max_iterations=10_000, max_nodes=100_000, min_vals=lo, max_vals=hi, shortcut_rounds=2)
    kin = dict(min_vals=lo, max_vals=hi, rho=args.rho, max_range=args.range, shortcut_rounds=args.shortcut,
               max_iterations=args.max_iterations)
    print(f"{'environment':22s} {'n':>4s} | {'geometric':>9s} {'ms med':>7s} {'p95':>6s} {'time s':>7s} |"
          f" {'FLASK':>6s} {'ms med':>7s} {'p95':>6s} {'time s':>7s} | {'hits':>4s} {'>1mm':>5s} {'limits':>6s}")
    total = np.zeros(6, int)
    for env, plist in problems.items():
        plist = [p for p in plist if p.get("valid", True)][: args.per_env]
        rows = []
        for i, pr in enumerate(plist):
            ctx = {**base, **world_obstacles_to_exact(create_collision_environment(pr))}
            q0, q1 = np.asarray(pr["start"], np.float32), np.asarray(pr["goals"], np.float32)[:1]
            if config_in_collision(ctx, np.vstack([q0, q1])).any():
                continue
            if i == 0:
                prrtc_plan(q0, q1, collision_context=ctx, **geo)
                flask_plan(q0, q1, ctx, VMAX, AMAX, **kin)
            t0 = time.perf_counter()
            g = prrtc_plan(q0, q1, collision_context=ctx, **geo)
            t1 = time.perf_counter()
            f = flask_plan(q0, q1, ctx, VMAX, AMAX, **kin)
            t2 = time.perf_counter()
            hit = deep = lim = False
            if f.solved:
                t, q, qd = f.sample(1e-3)
                n = 1 << int(np.ceil(np.log2(len(q))))                       # few shapes to compile
                dense = np.pad(q, ((0, n - len(q)), (0, 0)), "edge")
                hit, deep = (bool(config_in_collision(c, dense).any()) for c in (ctx, shrunk(ctx, 1e-3)))
                tol = 1 + 2e-4
                lim = bool((np.abs(qd) > VMAX * tol).any() or (np.abs(f.evaluate(t, 2)) > AMAX * tol).any()
                           or (q < lo - 2e-4).any() or (q > hi + 2e-4).any() or np.abs(qd[[0, -1]]).max() > 1e-6
                           or np.abs(q[0] - q0).max() > 1e-5 or np.abs(q[-1] - q1[0]).max() > 1e-5)
            rows.append((g.solved, 1e3 * (t1 - t0), stop_and_go(g.path) if g.solved else np.nan,
                         f.solved, 1e3 * (t2 - t1), f.duration if f.solved else np.nan, hit, deep, lim))
        if not rows:
            continue
        r = np.array(rows, float)
        both = (r[:, 0] > 0) & (r[:, 3] > 0)
        dur = r[both][:, [2, 5]].mean(0) if both.any() else (np.nan, np.nan)
        print(f"{env:22s} {len(r):4d} | {int(r[:, 0].sum()):9d} {np.median(r[:, 1]):7.1f} {np.percentile(r[:, 1], 95):6.1f}"
              f" {dur[0]:7.2f} | {int(r[:, 3].sum()):6d} {np.median(r[:, 4]):7.1f} {np.percentile(r[:, 4], 95):6.1f}"
              f" {dur[1]:7.2f} | {int(r[:, 6].sum()):4d} {int(r[:, 7].sum()):5d} {int(r[:, 8].sum()):6d}", flush=True)
        total += [len(r), *r[:, [0, 3, 6, 7, 8]].sum(0).astype(int)]
    print(f"all: {total[0]} problems, geometric solved {total[1]}, FLASK solved {total[2]}, "
          f"FLASK trajectories touching an obstacle {total[3]}, by over 1 mm {total[4]}, over a limit {total[5]}")


if __name__ == "__main__":
    main()
