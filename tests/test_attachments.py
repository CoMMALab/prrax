"""Held objects (attach_objects): the build's verdict against pyroffi's own attached model, in every
checker, and plans that respect the object.

    pytest tests/test_attachments.py
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxlie
import numpy as np
import pytest
from pyroffi.attachments import Attachment, AttachmentSet
from pyroffi.collision._geometry import Box, Sphere
from pyroffi.collision._obstacles import create_collision_environment

import benchmark_constrained as B
from prrax.jax import attach_objects, prrtc as P, prrtc_plan, prrtc_plan_batch
from prrax.jax.utils import build_prrtc_collision_context, load_vamp_problem

HAND = "panda_hand"
OFFSET = np.array([0.02, -0.01, 0.13])   # of the object's centre in the hand frame


@pytest.fixture(scope="module")
def setup():
    robot, coll = B.load_panda()
    problem = load_vamp_problem(B.PANDA.parent, problem="bookshelf_tall", index=1)
    obstacles = create_collision_environment(problem)
    return robot, coll, problem, obstacles, build_prrtc_collision_context(robot, coll, obstacles)


def held(robot, half=0.05, offset=OFFSET) -> AttachmentSet:
    T = jaxlie.SE3.from_rotation_and_translation(jaxlie.SO3.from_x_radians(0.3), jnp.asarray(offset)).wxyz_xyz
    return AttachmentSet.empty().attach(Attachment.from_geom(
        Box.from_center_and_half_lengths(jnp.zeros((1, 3)), jnp.full((1, 3), half)),
        list(robot.links.names).index(HAND), T))


def reference(robot, coll, obstacles, aset, q) -> np.ndarray:
    """Collides with the object's bounding sphere, by pyroffi's FK and distances: the world, and every
    robot sphere but the end effector's."""
    a = aset.attachments[0]
    c, r = a.bounding_sphere()
    names = list(robot.links.names)
    # by name, independent of attach_objects' tree walk
    hand = [i for i, n in enumerate(names) if n in ("panda_link7", "panda_link8", HAND, "panda_grasptarget")
            or "finger" in n]
    local, rad = np.asarray(coll.coll.pose.translation()), np.asarray(coll.coll.radius)
    T = jax.vmap(robot.forward_kinematics)(jnp.asarray(q))                        # (B, links, 7)
    p = jaxlie.SE3(T[:, a.parent_link_index]) @ jnp.asarray(c)
    hit = np.zeros(len(q), bool)
    for i in range(len(names)):
        ok = rad[i] > 0
        if i in hand or not ok.any():
            continue
        s = jaxlie.SE3(T[:, i][:, None]) @ jnp.asarray(local[i][ok])[None]
        d = jnp.linalg.norm(s - p[:, None], axis=-1) - r - rad[i][ok]
        hit |= np.asarray(d.min(-1) <= 0)
    ball = Sphere.from_center_and_radius(p, jnp.full((len(q),), r))
    from pyroffi.collision import collide
    for o in obstacles:
        d = np.asarray(collide(ball.reshape((len(q), 1)), o.reshape((1, -1)) if o.get_batch_axes() else o))
        hit |= d.reshape(len(q), -1).min(-1) <= 0
    return hit


def configs(robot, n=4096, seed=0):
    lo, hi = np.asarray(robot.joints.lower_limits), np.asarray(robot.joints.upper_limits)
    return np.random.default_rng(seed).uniform(lo, hi, (n, lo.size)).astype(np.float32)


def test_verdict_matches_pyroffi(setup) -> None:
    robot, coll, _, obstacles, ctx = setup
    q = configs(robot)
    bare = P.config_in_collision(ctx, q)
    for half in (0.02, 0.08):
        aset = held(robot, half)
        want = bare | reference(robot, coll, obstacles, aset, q)
        assert (want & ~bare).sum() > 20                    # the object matters
        actx = attach_objects(ctx, aset)
        for mode in ("binary", "binary_coarse"):
            got = P.config_in_collision(actx, q, collision_checker=mode)
            assert (got != want).mean() < 1e-3, mode        # float32 ties
    assert (P.config_in_collision(attach_objects(actx, None), q) == bare).all()


def test_no_rebuild_per_object(setup) -> None:
    robot, _, _, _, ctx = setup
    P.config_in_collision(ctx, configs(robot, 4))
    n = len(P._targets)
    for half in (0.01, 0.03):
        P.config_in_collision(attach_objects(ctx, held(robot, half)), configs(robot, 4))
    assert len(P._targets) == n


@pytest.mark.parametrize("mode", ["binary", "binary_coarse", "binary_coarse_coop"])
def test_plans_carry_the_object(setup, mode) -> None:
    """Every edge of a plan is clear for the object too, checked densely by the independent model."""
    robot, coll, problem, obstacles, ctx = setup
    aset = held(robot, 0.06)
    actx = attach_objects(ctx, aset)
    lo, hi = (np.asarray(x, np.float32) for x in (robot.joints.lower_limits, robot.joints.upper_limits))
    q = configs(robot, 4096, seed=3)
    free = q[~P.config_in_collision(actx, q)]
    N = 48
    pairs = free[:2 * N].reshape(N, 2, -1)
    kw = dict(max_iterations=5000, max_nodes=20000, num_new_samples=64, min_vals=lo, max_vals=hi, collision_checker=mode,
              shortcut_rounds=2)
    rs = prrtc_plan_batch(pairs[:, 0], pairs[:, 1:], collision_context=[actx] * N, **kw)
    assert sum(r.solved for r in rs) >= 0.9 * N
    bare = prrtc_plan_batch(pairs[:, 0], pairs[:, 1:], collision_context=[ctx] * N, **kw)

    def hits(rs) -> int:   # paths with a hit at the planner's own edge resolution
        dense, owner = [], []
        for k, r in enumerate(rs):
            for a, b in zip(r.path, r.path[1:]) if r.solved else ():
                n = 1 + int(np.ceil(np.linalg.norm(b - a) * 32))
                dense.append(a + (b - a) * np.linspace(0, 1, n)[:, None])
                owner += [k] * n
        dense, owner = np.concatenate(dense).astype(np.float32), np.array(owner)
        return len(set(owner[reference(robot, coll, obstacles, aset, dense) | P.config_in_collision(ctx, dense)]))

    assert hits(bare) >= 3          # ignoring the object would have hit
    assert hits(rs) == 0
