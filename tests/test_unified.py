"""The single planner behind every entry point, and the context plumbing around it.

1. The JAX entry (full and compact outputs) and the C entry (``backend="c"``) solve the same
   problem with valid paths, with either sampler.
2. The C entry is safe to call from several host threads at once.
3. A context whose obstacles are plain Python lists plans like one with arrays.
4. Joint-limit proofs: sampling bounds inside the limits keep the pruned self pairs; bounds
   outside them switch to the unpruned tables (and the C++ guard fails a call that does not).
5. The build memo of a context follows its sphere model when that is replaced in place.
6. A constrained shortcut keeps the goal (needs the mcvamp problem sets).

    pytest tests/test_unified.py
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import jax.numpy as jnp
import numpy as np
import pytest
from pyroffi.collision._obstacles import create_collision_environment

import benchmark_constrained as B
from prrax.jax import prrtc, prrtc_plan, prrtc_plan_batch
from prrax.jax.utils import build_prrtc_collision_context, load_vamp_problem


@pytest.fixture(scope="module")
def setup():
    robot, coll = B.load_panda()
    problem = load_vamp_problem(B.PANDA.parent, problem="bookshelf_tall", index=1)
    obstacles = create_collision_environment(problem)
    ctx = build_prrtc_collision_context(robot, coll, obstacles)
    lo = np.asarray(robot.joints.lower_limits, np.float32)
    hi = np.asarray(robot.joints.upper_limits, np.float32)
    start = np.asarray(problem["start"], np.float32)
    goal = np.asarray(problem["goals"][0], np.float32)

    def valid(r) -> bool:
        if (
            not r.solved
            or not np.allclose(r.path[0], start, atol=1e-4)
            or not np.allclose(r.path[-1], goal, atol=1e-4)
        ):
            return False
        # every waypoint and 32 per rad between them, by the build's own checker
        dense = [r.path[:1]]
        for a, b in zip(r.path[:-1], r.path[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) * 32)))
            dense.append(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
        return not prrtc.config_in_collision(ctx, np.concatenate(dense)).any()

    kw = dict(
        max_iterations=5000,
        step_size=0.5,
        num_new_samples=64,
        max_nodes=50_000,
        dynamic_domain=False,
        min_vals=lo,
        max_vals=hi,
        warps_per_problem=1,
    )
    return robot, coll, obstacles, ctx, start, goal, kw, valid


@pytest.mark.parametrize("sampler", ["halton", "halton_cp"])
def test_entry_points_agree(setup, sampler: str) -> None:
    _, _, _, ctx, start, goal, kw, valid = setup
    kw = dict(kw, sampler=sampler)
    full = prrtc_plan(start, goal[None], collision_context=ctx, return_trees=True, **kw)
    compact = prrtc_plan(start, goal[None], collision_context=ctx, **kw)
    direct = prrtc_plan(start, goal[None], collision_context=ctx, backend="c", **kw)
    assert valid(full) and valid(compact) and valid(direct)
    assert full.tree_a_configs is not None and compact.tree_a_configs is None
    batch = prrtc_plan_batch(
        np.stack([start] * 3),
        np.stack([goal[None]] * 3),
        collision_context=[ctx] * 3,
        backend="c",
        **kw,
    )
    assert all(valid(r) for r in batch)


def test_direct_entry_concurrent(setup) -> None:
    _, _, _, ctx, start, goal, kw, valid = setup
    prrtc_plan(start, goal[None], collision_context=ctx, backend="c", **kw)  # build once
    with ThreadPoolExecutor(4) as ex:
        rs = list(
            ex.map(
                lambda _: prrtc_plan(start, goal[None], collision_context=ctx, backend="c", **kw),
                range(16),
            )
        )
    assert all(valid(r) for r in rs)


def test_plain_list_obstacles(setup) -> None:
    _, _, _, ctx, start, goal, kw, valid = setup
    as_lists = dict(
        ctx,
        **{
            k: np.asarray(ctx[k]).tolist()
            for k in ("world_spheres", "world_capsules", "world_boxes", "world_halfspaces")
            if k in ctx
        },
    )
    for backend in ("jax", "c"):
        assert valid(
            prrtc_plan(start, goal[None], collision_context=as_lists, backend=backend, **kw)
        )


def test_proof_bounds(setup) -> None:
    _, _, _, ctx, start, goal, kw, valid = setup
    lo, hi = ctx["proof_bounds"]
    assert ctx["unpruned_self_pairs"] is not None
    assert len(ctx["unpruned_self_pairs"]["self_pairs"]) > len(
        ctx["self_pairs"]
    )  # the proofs prune pairs
    # default [-pi, pi] bounds plan on the unpruned tables, validly
    with pytest.warns(UserWarning, match="joint limits"):
        r = prrtc_plan(
            start, goal[None], collision_context=ctx, **dict(kw, min_vals=None, max_vals=None)
        )
    assert valid(r)
    assert prrtc._for_bounds(ctx, lo, hi) is ctx
    with pytest.warns(UserWarning, match="joint limits"):
        wide = prrtc._for_bounds(ctx, np.full_like(lo, -np.pi), np.full_like(hi, np.pi))
    assert wide is not ctx and wide["proof_bounds"] is None
    assert np.array_equal(wide["self_pairs"], ctx["unpruned_self_pairs"]["self_pairs"])


def test_targets_memo_follows_model(setup, monkeypatch) -> None:
    _, _, _, ctx, *_ = setup
    built = []
    monkeypatch.setattr(
        prrtc._grim_build,
        "planner_targets",
        lambda c, ee, edge=None: built.append(1) or (f"t{len(built)}",) * 6,
    )
    monkeypatch.setattr(prrtc, "_targets", {})
    c = dict(ctx)
    c.pop("_prrax_targets_cache", None)
    first = prrtc._planner_targets(c, ())
    assert prrtc._planner_targets(c, ()) == first and len(built) == 1
    c["self_pairs"] = c["self_pairs"][:-1].copy()  # the model changes in place
    assert prrtc._planner_targets(c, ()) != first and len(built) == 2


@pytest.mark.requires_mcvamp
def test_constrained_shortcut_keeps_goal() -> None:
    robot, coll = B.load_panda()
    ctx = B.make_context(robot, coll, maze=False)
    lo = jnp.asarray(robot.joints.lower_limits, jnp.float32)
    hi = jnp.asarray(robot.joints.upper_limits, jnp.float32)
    probs = B.load_problems("plane")[200:204]
    rs = prrtc_plan_batch(
        np.asarray([p["start"] for p in probs]),
        np.asarray([p["goal"] for p in probs])[:, None],
        collision_context=[dict(ctx, world_boxes=p["boxes"]) for p in probs],
        constraints=[[B.tsr_constraint(robot, p["tsr"])] for p in probs],
        max_iterations=2000,
        step_size=1.0,
        num_new_samples=64,
        max_nodes=20_000,
        dynamic_domain=False,
        min_vals=lo,
        max_vals=hi,
        shortcut_rounds=2,
    )
    for r, p in zip(rs, probs):
        assert r.solved
        assert np.allclose(r.path[-1], p["goal"], atol=1e-3), "the shortcut dropped the goal"
