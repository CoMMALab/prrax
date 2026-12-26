"""FLASK-RRTConnect: steering against its optimality conditions, limits, timed trajectories checked by
independent sampling, moving ends, batches, held objects.

    pytest tests/test_flask.py
"""

from __future__ import annotations

import jax.numpy as jnp
import jaxlie
import numpy as np
import pytest
from pyroffi.attachments import Attachment, AttachmentSet
from pyroffi.collision._geometry import Sphere
from pyroffi.collision._obstacles import create_collision_environment

import benchmark_constrained as B
from prrax.jax import attach_objects, flask_plan, flask_plan_batch
from prrax.jax.flask import edge_check
from prrax.jax.prrtc import config_in_collision
from prrax.jax.utils import build_prrtc_collision_context, load_vamp_problem

VMAX = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
AMAX = np.full(7, 7.5)


@pytest.fixture(scope="module")
def setup():
    robot, coll = B.load_panda()
    problem = load_vamp_problem(B.PANDA.parent, problem="bookshelf_tall", index=1)
    ctx = build_prrtc_collision_context(robot, coll, create_collision_environment(problem))
    lo, hi = (np.asarray(x, np.float32) for x in (robot.joints.lower_limits, robot.joints.upper_limits))
    return robot, ctx, np.asarray(problem["start"], np.float32), np.asarray(problem["goals"], np.float32), lo, hi


def assert_valid(r, ctx, q0, goal, lo, hi, v0=0.0, v1=0.0) -> None:
    assert r.solved
    t = np.linspace(0, r.duration, 1024)
    q, qd, qdd = (r.evaluate(t, k) for k in range(3))
    np.testing.assert_allclose(q[0], q0, atol=1e-5)
    np.testing.assert_allclose(q[-1], goal, atol=1e-5)
    np.testing.assert_allclose(qd[0], v0, atol=1e-5)
    np.testing.assert_allclose(qd[-1], v1, atol=1e-5)
    assert (np.abs(qd) <= VMAX * 1.0002).all() and (np.abs(qdd) <= AMAX * 1.0002).all()
    assert (q >= lo - 2e-4).all() and (q <= hi + 2e-4).all()
    # position and velocity are continuous, and velocity is the derivative of position
    np.testing.assert_allclose(np.gradient(q, t, axis=0)[2:-2], qd[2:-2], atol=0.02 * VMAX.max())
    # contact at most between the planner's samples: none after shrinking the world by a millimetre
    thin = {**ctx, "world_boxes": ctx["world_boxes"] - np.r_[np.zeros(12), np.full(3, 1e-3)].astype(np.float32),
            "world_capsules": ctx["world_capsules"] - np.r_[np.zeros(6), 1e-3].astype(np.float32)}
    assert not config_in_collision(thin, q.astype(np.float32)).any()


def test_steering_is_optimal(setup) -> None:
    """The duration is the cheapest among a dense scan, wherever the limits do not bind."""
    _, ctx, *_, lo, hi = setup
    rng = np.random.default_rng(0)
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    z0, z1 = (np.c_[mid + 0.3 * half * rng.uniform(-1, 1, (200, 7)), rng.uniform(-1, 1, (200, 7))] for _ in range(2))
    rho = 5.0
    T, within, _ = edge_check(ctx, z0, z1, 1e3, 1e4, min_vals=lo, max_vals=hi, rho=rho)
    d, u, v = z1[:, :7] - z0[:, :7], z0[:, 7:], z1[:, 7:]

    def cost(T):
        return (12 * (d * d).sum(-1) / T**3 - 12 * ((u + v) * d).sum(-1) / T**2
                + 4 * (u * u + u * v + v * v).sum(-1) / T + rho * T)
    scan = cost(np.geomspace(1e-2, 1e2, 20000)[:, None])
    ok = T > 0
    assert ok.mean() > 0.6 and within[ok].all()
    # where T* leaves the joint range a longer duration is used, which costs more
    best = cost(np.where(ok, T, 1.0)) <= scan.min(0) * (1 + 1e-4)
    assert best[ok].mean() > 0.8 and (cost(np.where(ok, T, 1.0)) >= scan.min(0) * (1 - 1e-4))[ok].all()


def test_plan(setup) -> None:
    _, ctx, q0, goals, lo, hi = setup
    for seed in range(3):
        r = flask_plan(q0, goals[0], ctx, VMAX, AMAX, min_vals=lo, max_vals=hi, seed=seed)
        assert_valid(r, ctx, q0, goals[0], lo, hi)
    slow = flask_plan(q0, goals[0], ctx, VMAX / 4, AMAX / 4, min_vals=lo, max_vals=hi)
    assert slow.solved and slow.duration > 1.5 * r.duration
    assert np.abs(slow.sample(0.01)[2]).max() <= VMAX.max() / 4 * 1.001


def test_shortcuts_never_cost_more(setup) -> None:
    _, ctx, q0, goals, lo, hi = setup
    costs = [np.mean([r.cost for r in flask_plan_batch(np.stack([q0] * 16), np.stack([goals[:1]] * 16), ctx, VMAX, AMAX,
                                                       min_vals=lo, max_vals=hi, shortcut_rounds=n)]) for n in (0, 3)]
    assert costs[1] < costs[0]


def test_moving_ends_and_batch(setup) -> None:
    """Starts and goals in motion, eight problems in one launch, each with its own world."""
    _, ctx, q0, goals, lo, hi = setup
    rng = np.random.default_rng(1)
    v0, v1 = 0.15 * VMAX * rng.uniform(-1, 1, (2, 8, 7))
    empty = {**ctx, **{k: np.zeros((0, n), np.float32) for k, n in (("world_boxes", 15), ("world_capsules", 7),
                                                                    ("world_spheres", 4))}}
    ctxs = [ctx, empty] * 4
    rs = flask_plan_batch(np.stack([q0] * 8), np.stack([goals[:1]] * 8), ctxs, VMAX, AMAX, v0, v1[:, None],
                          min_vals=lo, max_vals=hi)
    for r, c, a, b in zip(rs, ctxs, v0, v1):
        assert_valid(r, c, q0, goals[0], lo, hi, a, b)


def test_held_object(setup) -> None:
    robot, ctx, q0, goals, lo, hi = setup
    ball = Attachment.from_geom(Sphere.from_center_and_radius(jnp.zeros((1, 3)), jnp.array([0.05])),
                                list(robot.links.names).index("panda_hand"),
                                jaxlie.SE3.from_translation(jnp.array([0.0, 0.0, 0.13])).wxyz_xyz)
    held = attach_objects(ctx, AttachmentSet.empty().attach(ball))
    q = np.random.default_rng(2).uniform(lo, hi, (2048, 7)).astype(np.float32)
    free = q[~config_in_collision(held, q)][:32].reshape(16, 2, 7)
    rs = flask_plan_batch(free[:, 0], free[:, 1:], held, VMAX, AMAX, min_vals=lo, max_vals=hi)
    assert sum(r.solved for r in rs) >= 15
    for r, (a, b) in zip(rs, free):
        if r.solved:
            assert_valid(r, held, a, b, lo, hi)


def test_leaves_a_start_in_collision(setup) -> None:
    """A start just inside an obstacle is left, and reported; the rest of the path is clear."""
    _, ctx, q0, goals, lo, hi = setup
    q = np.random.default_rng(4).uniform(lo, hi, (4096, 7)).astype(np.float32)
    hit = config_in_collision(ctx, q)
    a, b = q[hit][:512], q[~hit][:512]
    free = b                                              # bisect to the boundary of the obstacles
    for _ in range(14):
        mid = (a + free) / 2
        h = config_in_collision(ctx, mid)[:, None]
        a, free = np.where(h, mid, a), np.where(h, free, mid)
    starts = a[config_in_collision(ctx, a)][:16]
    assert len(starts) == 16
    rs = flask_plan_batch(starts, np.stack([goals[:1]] * 16), ctx, VMAX, AMAX, min_vals=lo, max_vals=hi)
    assert sum(r.solved for r in rs) >= 14 and all(r.roots_in_collision == 1 for r in rs)
    for r, a0 in zip(rs, starts):
        if r.solved:
            q = r.evaluate(np.linspace(0, r.duration, 1024)).astype(np.float32)
            far = np.linalg.norm(q - a0, axis=1) > 1 / 32
            assert config_in_collision(ctx, q)[far].mean() < 0.01      # grazes only (see assert_valid)
    assert flask_plan(q0, goals[0], ctx, VMAX, AMAX, min_vals=lo, max_vals=hi).roots_in_collision == 0


def test_unsolvable_and_bad_input(setup) -> None:
    _, ctx, q0, goals, lo, hi = setup
    q = np.random.default_rng(3).uniform(lo, hi, (512, 7)).astype(np.float32)
    blocked = q[config_in_collision(ctx, q)][0]
    r = flask_plan(q0, blocked, ctx, VMAX, AMAX, min_vals=lo, max_vals=hi, max_iterations=2000)
    assert not r.solved and r.q is None and r.duration == float("inf")
    with pytest.raises(ValueError):
        flask_plan(q0, goals[0], ctx, 0.0, AMAX)
    with pytest.raises(ValueError):
        flask_plan(q0, goals[0], ctx, VMAX, np.inf)
