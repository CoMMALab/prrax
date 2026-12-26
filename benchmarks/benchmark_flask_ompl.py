"""prrax's FLASK planner (GPU) against OMPL's own (one CPU core) on the Panda MotionBenchMaker problems.

OMPL is the paper authors' implementation: RRTConnect in ``FlatStateSpace`` with batched VAMP collision checks
(ompl_flask/, built from the benchmarks/ompl submodule by ompl_flask/build.sh). Both planners get the same
obstacles, joint limits, rho and collision-check spacing, and both simplify the result; each has the tree step
that suits it. Two settings:

    velocity       position and velocity limits: what OMPL's planner supports as shipped
    acceleration   acceleration limits as well; OMPL gets a motion validator that rejects edges over them

Problems whose start or goal collides (by prrax's check) are skipped for both. Every trajectory of either is
then checked by the same code, prrax's collision check on 1 ms samples: 'hits' touch an obstacle, '>1mm' still
do with the world shrunk by 1 mm, 'limits' break a limit of the setting. Times are the whole call, from
obstacle arrays to trajectory. 'dur' is the mean trajectory duration over problems both solved.

    python benchmarks/benchmark_flask_ompl.py [--per-env 100] [--settings velocity acceleration]
        [--rho RHO] [--range 1.0] [--ompl-rho RHO] [--ompl-range R] [--csv FILE]

Each planner at its own defaults: --rho 900 --ompl-rho 5 --samples-per-rad 32
"""

from __future__ import annotations

import argparse
import csv
import pickle
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from pyroffi.collision._obstacles import create_collision_environment

import benchmark_constrained as B
from benchmark_flask import AMAX, VMAX, shrunk
from prrax.jax import flask_plan
from prrax.jax.flask import FlatTrajectory
from prrax.jax.prrtc import config_in_collision
from prrax.jax.utils import build_prrtc_collision_context, world_obstacles_to_exact

RUNNER = Path(__file__).resolve().parent / "ompl_flask" / "build" / "ompl_flask"
NO_LIMIT = np.full(7, 1e6)


def load(per_env: int, base: dict) -> list[tuple]:
    """(environment, start, goal, collision context) of every problem with free ends."""
    problems = pickle.loads((B.PANDA / "problems.pkl").read_bytes())["problems"]
    out = []
    for env, items in problems.items():
        for p in [p for p in items if p.get("valid", True)][:per_env]:
            ctx = {**base, **world_obstacles_to_exact(create_collision_environment(p))}
            q0, q1 = np.asarray(p["start"], np.float32), np.asarray(p["goals"][0], np.float32)
            if not config_in_collision(ctx, np.vstack([q0, q1])).any():
                out.append((env, q0, q1, ctx))
    return out


def run_ompl(problems, lo, hi, rho, step, accel: bool, args) -> list[tuple[float, FlatTrajectory, int]]:
    """(seconds, trajectory, status) of each problem."""
    text = lambda *arrays: " ".join(f"{x:.9g}" for a in arrays for x in np.ravel(a))   # noqa: E731
    lines = [text(rho, step, args.time_limit, args.samples_per_rad), f"{int(accel)} 1 {args.seed + 1}",
             text(lo, hi, VMAX, AMAX), str(len(problems))]
    for _, q0, q1, ctx in problems:
        lines.append(text(q0, q1))
        lines += [f"{len(ctx[k])} {text(ctx[k])}" for k in ("world_spheres", "world_capsules", "world_boxes")]
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "problems", Path(tmp) / "results"
        src.write_text("\n".join(lines) + "\n")
        subprocess.run([RUNNER, src, dst], check=True)
        rows = [np.array(line.split(), float) for line in dst.read_text().splitlines()]
    if len(rows) != len(problems):
        raise RuntimeError(f"ompl_flask answered {len(rows)} of {len(problems)} problems")
    out = []
    for r in rows:
        k = r[5:].reshape(-1, 15)
        traj = FlatTrajectory(True, k[:, :7], k[:, 7:14], k[:, 14]) if r[0] == 1 else FlatTrajectory(False)
        out.append((r[1:4].sum(), traj, int(r[0])))
    return out


def run_prrax(problems, lo, hi, rho, step, accel: bool, args) -> list[tuple[float, FlatTrajectory, int]]:
    out = []
    for i, (_, q0, q1, ctx) in enumerate(problems):
        plan = lambda: flask_plan(q0, q1[None], ctx, VMAX, AMAX if accel else NO_LIMIT, min_vals=lo, max_vals=hi,   # noqa: B023, E731
                                  rho=rho, max_range=step, max_iterations=args.max_iterations, seed=args.seed)
        if i == 0:
            plan()                                                  # build and load
        t0 = time.perf_counter()
        r = plan()
        out.append((time.perf_counter() - t0, r, int(r.solved)))
    return out


def check(traj: FlatTrajectory, q0, q1, ctx, lo, hi, accel: bool) -> tuple[bool, bool, bool]:
    """(hits, hits by over 1 mm, breaks a limit or misses an end)."""
    t, q, qd = traj.sample(1e-3)
    n = 1 << int(np.ceil(np.log2(len(q))))                          # few shapes to compile
    dense = np.pad(q, ((0, n - len(q)), (0, 0)), "edge").astype(np.float32)
    hit, deep = (bool(config_in_collision(c, dense).any()) for c in (ctx, shrunk(ctx, 1e-3)))
    tol = 1 + 2e-4
    over = ((np.abs(qd) > VMAX * tol).any() or (q < lo - 2e-4).any() or (q > hi + 2e-4).any()
            or np.abs(qd[[0, -1]]).max() > 1e-6 or max(np.abs(q[0] - q0).max(), np.abs(q[-1] - q1).max()) > 1e-5)
    if accel:
        over = over or (np.abs(traj.evaluate(t, 2)) > AMAX * tol).any()
    return hit, deep, bool(over)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-env", type=int, default=100)
    ap.add_argument("--settings", nargs="+", choices=["velocity", "acceleration"], default=["velocity", "acceleration"])
    ap.add_argument("--rho", type=float, default=float(AMAX.min() ** 2), help="cost of a second, both planners")
    ap.add_argument("--range", type=float, default=1.0, help="seconds of motion per tree step (prrax)")
    ap.add_argument("--ompl-rho", type=float, default=None, help="another rho for OMPL")
    ap.add_argument("--ompl-range", type=float, default=0.0,
                    help="the same for OMPL; 0 is its default, far better for it here than prrax's 1 s")
    ap.add_argument("--samples-per-rad", type=float, default=64, help="OMPL's collision checks; prrax's build has 64")
    ap.add_argument("--time-limit", type=float, default=10.0, help="seconds per problem (OMPL)")
    ap.add_argument("--max-iterations", type=int, default=200_000, help="samples per problem (prrax)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", type=Path, help="write a row per problem and planner")
    args = ap.parse_args()
    if not RUNNER.exists():
        raise SystemExit(f"{RUNNER} is missing: run benchmarks/ompl_flask/build.sh")

    robot, coll = B.load_panda()
    lo, hi = (np.asarray(x, np.float32) for x in (robot.joints.lower_limits, robot.joints.upper_limits))
    problems = load(args.per_env, build_prrtc_collision_context(robot, coll, []))
    envs = list(dict.fromkeys(p[0] for p in problems))
    names = np.array([p[0] for p in problems])
    settings = {"OMPL": (args.rho if args.ompl_rho is None else args.ompl_rho,
                         args.ompl_range), "prrax": (args.rho, args.range)}
    rows = []
    for setting in args.settings:
        accel = setting == "acceleration"
        table = {}
        for name, run in (("OMPL", run_ompl), ("prrax", run_prrax)):
            res = run(problems, lo, hi, *settings[name], accel, args)
            r = np.full((len(res), 6), np.nan)                      # solved, ms, duration, hit, deep, limit
            for i, ((sec, traj, status), (env, q0, q1, ctx)) in enumerate(zip(res, problems)):
                r[i, :2] = traj.solved, 1e3 * sec
                r[i, 3:] = check(traj, q0, q1, ctx, lo, hi, accel) if traj.solved else 0
                if traj.solved:
                    r[i, 2] = traj.duration
                rows.append(dict(setting=setting, planner=name, environment=env, problem=i, status=status,
                                 ms=r[i, 1], duration=r[i, 2], hit=int(r[i, 3]), hit_1mm=int(r[i, 4]), limit=int(r[i, 5])))
            table[name] = r
        print(f"\n{setting} limits; (rho, range): "
              + ", ".join(f"{k} ({v[0]:g}, {v[1] or 'default'})" for k, v in settings.items()))
        head = f"{'solved':>6s} {'med ms':>7s} {'mean':>7s} {'p95':>7s} {'dur s':>6s} {'hits':>4s} {'>1mm':>4s} {'limits':>6s}"
        print(f"{'':17s} {'n':>3s} | {'OMPL, 1 core':^54s} | {'prrax, GPU':^54s}\n{'':21s} | {head} | {head}")
        both = (table["OMPL"][:, 0] > 0) & (table["prrax"][:, 0] > 0)
        for env in [*envs, "all"]:
            m = np.ones(len(names), bool) if env == "all" else names == env
            cells = []
            for r in table.values():
                a = r[m]
                dur = r[m & both, 2].mean() if (m & both).any() else np.nan
                cells.append(f"{int(a[:, 0].sum()):6d} {np.median(a[:, 1]):7.2f} {a[:, 1].mean():7.2f} "
                             f"{np.percentile(a[:, 1], 95):7.2f} {dur:6.2f} {int(a[:, 3].sum()):4d} {int(a[:, 4].sum()):4d} "
                             f"{int(a[:, 5].sum()):6d}")
            print(f"{env:17s} {m.sum():3d} | " + " | ".join(cells), flush=True)
    invalid = sum(r["status"] == -1 for r in rows)
    if invalid:
        print(f"\n{invalid} OMPL runs did not start: VAMP's Panda calls the start or goal invalid (counted as unsolved)")
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
