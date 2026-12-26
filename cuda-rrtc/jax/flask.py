"""FLASK-RRTConnect: kinodynamic planning for fully actuated arms through differential flatness.

Duong, Ramsey, Kingston, Thomason, Kavraki, "Ultrafast Sampling-based Kinodynamic Planning via
Differential Flatness", T-RO 2026 (arXiv 2603.16059), as in OMPL's ``FlatStateSpace``. The planner
(``CUDA/prrtc_flat.cu``) searches states ``[q, qd]`` with pRRTC's parallel RRT-Connect; its edges are the
closed-form cubics of least ``int |qdd|^2 dt + rho T``. The result is a trajectory in time: continuous in
position and velocity, within the position, velocity and acceleration limits everywhere (tested on the
polynomials, not on samples) and free of collisions at samples 1/64 rad apart (the context's
``resolution``, a build option). As any sampled check it can miss a graze of a millimetre or so: inflate
the obstacles by the clearance you need. A start or goal that is itself in collision is left as the
geometric planner would: samples within 1/32 rad of it are not checked (``roots_in_collision`` counts them).

Torque limits are not checked: evaluate the trajectory and check them (pyroffi's inverse dynamics, with
``Robot.with_attachments`` for a payload). TSR constraints and heightmap worlds are not supported.
"""

from __future__ import annotations

from typing import NamedTuple, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .prrtc import ATT_MAX, ATT_STRIDE, _for_bounds, _pack_worlds, _planner_targets

_KNOTS, _HEAD = 128, 8   # prrtc_flat.cu


class FlatTrajectory(NamedTuple):
    """A piecewise-cubic trajectory: at ``times[k]`` the joints are at ``q[k]`` moving at ``qd[k]``."""

    solved: bool
    q: Optional[np.ndarray] = None          # [K, dim]
    qd: Optional[np.ndarray] = None         # [K, dim]
    times: Optional[np.ndarray] = None      # [K], from 0
    cost: float = float("inf")              # control effort + rho * duration
    iterations: int = 0                     # samples, over all blocks
    tree_sizes: tuple[int, int] = (0, 0)
    roots_in_collision: int = 0             # starts and goals of the problem that collide themselves

    @property
    def duration(self) -> float:
        return float(self.times[-1]) if self.solved else float("inf")

    def evaluate(self, t, level: int = 0) -> np.ndarray:
        """Positions (``level`` 0), velocities (1) or accelerations (2) at times ``t``, clamped to the
        trajectory. Accelerations jump at the knots; there the later segment's is returned."""
        t = np.clip(np.asarray(t, float), 0.0, self.times[-1])
        k = np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, len(self.times) - 2)
        T = (self.times[k + 1] - self.times[k])[..., None]
        s = (t - self.times[k])[..., None]
        q0, v0, q1, v1 = self.q[k], self.qd[k], self.q[k + 1], self.qd[k + 1]
        m = (q1 - q0) / T
        a2, a3 = (3 * m - 2 * v0 - v1) / T, (v0 + v1 - 2 * m) / T**2
        if level == 0:
            return q0 + s * (v0 + s * (a2 + s * a3))
        if level == 1:
            return v0 + s * (2 * a2 + 3 * s * a3)
        if level == 2:
            return 2 * a2 + 6 * s * a3
        raise ValueError("level is 0 (position), 1 (velocity) or 2 (acceleration)")

    def sample(self, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(t, q, qd)`` every ``dt`` seconds at most, both ends included."""
        t = np.linspace(0.0, self.duration, max(2, int(np.ceil(self.duration / dt)) + 1))
        return t, self.evaluate(t), self.evaluate(t, 1)


def _limits(robot, lo, hi, vmax, amax):
    j, dim = robot.joints, int(robot.joints.num_actuated_joints)
    full = lambda x: np.broadcast_to(np.asarray(x, np.float32), (dim,))   # noqa: E731
    out = [full(j.lower_limits if lo is None else lo), full(j.upper_limits if hi is None else hi), full(vmax), full(amax)]
    if not all(np.isfinite(x).all() for x in out):
        raise ValueError("every joint needs finite position, velocity and acceleration limits (pass min_vals / max_vals)")
    if not ((out[1] > out[0]).all() and (out[2] > 0).all() and (out[3] > 0).all()):
        raise ValueError("limits must be min_vals < max_vals, max_velocity > 0, max_acceleration > 0")
    return out


def _rho(rho, amax) -> float:
    # A path from rest to rest peaks at |qdd| = sqrt(rho) (from its T*), so rho = amax^2 just meets the
    # limits. Asking for four times the acceleration and letting `steer` stretch the edges that break a
    # limit gives trajectories ~25% shorter (MBM, YAM) at the same success and time; more changes little.
    rho = 16.0 * float(np.min(amax)) ** 2 if rho is None else float(rho)
    if not rho > 0:
        raise ValueError("rho must be > 0")
    return rho


def _world_inputs(contexts, limits):
    if any(c.get("heightmap") is not None for c in contexts):
        raise ValueError("flask_plan does not support heightmap worlds")
    contexts = [_for_bounds(c, *limits[:2]) for c in contexts]
    names = {_planner_targets(c, (), flat=True) for c in contexts}
    if len(names) != 1:
        raise ValueError("every problem in a batch must share one robot and sphere model")
    worlds = _pack_worlds(contexts)
    held = [np.zeros((ATT_MAX, ATT_STRIDE), np.float32) if c.get("attached") is None else c["attached"] for c in contexts]
    return names.pop(), [*limits, *worlds, *held], {f"mw{k}": np.int32(w.shape[1]) for k, w in enumerate(worlds[:4])}


def _pack(arrays) -> np.ndarray:
    return np.concatenate([np.asarray(a, np.float32).ravel() for a in arrays])


def flask_plan_batch(
    starts,
    goals,
    collision_context: dict | Sequence[dict],
    max_velocity,
    max_acceleration,
    start_velocities=None,
    goal_velocities=None,
    min_vals=None,
    max_vals=None,
    rho: Optional[float] = None,
    max_range: float = 1.0,
    max_iterations: int = 200_000,
    max_nodes: int = 50_000,
    num_blocks: int = 128,
    shortcut_rounds: int = 3,
    seed: int = 0,
) -> list[FlatTrajectory]:
    """Trajectories from ``starts`` [B, dim] to any of ``goals`` [B, G, dim], one launch.

    ``max_velocity`` / ``max_acceleration``: per joint (or one for all), rad/s and rad/s^2.
    ``start_velocities`` / ``goal_velocities``: shapes of starts / goals; at rest by default.
    ``rho``: the cost of a second against control effort; larger is faster. Default: 16 times the
    smallest acceleration limit squared.
    ``max_range``: seconds of motion added to a tree at once. ``max_iterations``: samples per problem,
    over all ``num_blocks`` GPU blocks. ``shortcut_rounds``: see ``pairs_kernel``.
    ``collision_context``: one for all problems or one each (``build_prrtc_collision_context``, with
    ``attach_objects`` for held objects)."""
    q0, q1 = np.asarray(starts, np.float32), np.asarray(goals, np.float32)
    if q0.ndim != 2 or q1.ndim != 3 or len(q0) != len(q1) or q0.shape[1] != q1.shape[2]:
        raise ValueError(f"starts [B, dim] and goals [B, G, dim] expected, got {q0.shape} and {q1.shape}")
    (B, G, dim) = q1.shape
    contexts = [collision_context] * B if isinstance(collision_context, dict) else list(collision_context)
    if len(contexts) != B:
        raise ValueError(f"{len(contexts)} collision contexts for {B} problems")
    if dim != int(contexts[0]["robot"].joints.num_actuated_joints):
        raise ValueError(f"configurations must have the robot's actuated joints, got {dim}")
    v0 = np.zeros_like(q0) if start_velocities is None else np.asarray(start_velocities, np.float32).reshape(q0.shape)
    v1 = np.zeros_like(q1) if goal_velocities is None else np.asarray(goal_velocities, np.float32).reshape(q1.shape)
    if not max_range > 0 or min(max_iterations, num_blocks, max_nodes - G) < 1:
        raise ValueError("max_range, max_iterations, num_blocks and max_nodes (> goals) must be positive")
    limits = _limits(contexts[0]["robot"], min_vals, max_vals, max_velocity, max_acceleration)
    names, inputs, attrs = _world_inputs(contexts, limits)
    row = 2 * dim + 1
    out = np.asarray(jax.ffi.ffi_call(names[0], jax.ShapeDtypeStruct((B, _HEAD + _KNOTS * row), jnp.float32))(
        _pack([*inputs, np.concatenate((q0, v0), -1), np.concatenate((q1, v1), -1)]),
        batch=np.int32(B), goals=np.int32(G), max_nodes=np.int32(max_nodes), max_iterations=np.int32(max_iterations),
        blocks=np.int32(num_blocks), shortcut_rounds=np.int32(shortcut_rounds), seed=np.int32(seed),
        rho=np.float32(_rho(rho, limits[3])), range=np.float32(max_range), **attrs))
    results = []
    for r in out:
        info = dict(iterations=int(r[2]), tree_sizes=(min(int(r[3]), max_nodes), min(int(r[4]), max_nodes)),
                    roots_in_collision=int(r[7]))
        if int(r[0]) != 1:
            results.append(FlatTrajectory(False, **info))
            continue
        k = r[_HEAD:_HEAD + int(r[1]) * row].reshape(-1, row).astype(np.float64)
        results.append(FlatTrajectory(True, k[:, :dim], k[:, dim:-1], np.cumsum(k[:, -1]), float(r[6]), **info))
    return results


def flask_plan(start, goals, collision_context: dict, max_velocity, max_acceleration, start_velocity=None,
               goal_velocities=None, **kw) -> FlatTrajectory:
    """One problem of :func:`flask_plan_batch`: ``start`` [dim] to any of ``goals`` [G, dim]."""
    lift = lambda x: None if x is None else np.asarray(x)[None]   # noqa: E731
    return flask_plan_batch(lift(start), np.atleast_2d(goals)[None], collision_context, max_velocity,
                            max_acceleration, lift(start_velocity), goal_velocities, **kw)[0]


def edge_check(collision_context: dict, z0, z1, max_velocity, max_acceleration, durations=None, min_vals=None,
               max_vals=None, rho: Optional[float] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The planner's own steering and checks on edges between flat states ``z0`` and ``z1`` [E, 2 dim]:
    ``(durations, within_limits, collision_free)`` [E]. ``durations`` fixes them, else each is steered (0:
    no duration meets the limits)."""
    z0, z1 = np.atleast_2d(z0), np.atleast_2d(z1)
    limits = _limits(collision_context["robot"], min_vals, max_vals, max_velocity, max_acceleration)
    names, inputs, attrs = _world_inputs([collision_context], limits)
    T = np.zeros(len(z0)) if durations is None else np.asarray(durations)
    out = np.asarray(jax.ffi.ffi_call(names[2], jax.ShapeDtypeStruct((len(z0), 3), jnp.float32))(
        _pack([*inputs, np.concatenate((z0, z1, T[:, None]), -1)]), rho=np.float32(_rho(rho, limits[3])), **attrs))
    return out[:, 0], out[:, 1] > 0.5, out[:, 2] > 0.5
