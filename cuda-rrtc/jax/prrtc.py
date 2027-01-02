"""
pRRTC - Parallel Rapidly-exploring Random Tree JAX Interface.

This module provides a JAX FFI wrapper for the pRRTC motion planner, which finds
collision-free paths in configuration space using a parallel CUDA implementation.

The planner is compiled per robot through GRiM (see ``_grim_build``): the robot's kinematics
(cricket2's straight-line trace) and sphere model are baked into the build, so a call passes
only starts, goals, joint limits and world obstacles.

Key features:
  - Two-tree bidirectional planning (start and goal trees)
  - Parallel tree expansion using CUDA, one block per sample
  - Halton sequence sampling for better configuration space coverage
  - Dynamic tree balancing for efficient search
  - Batched planning: every problem has its own world and runs on its own stream
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import NamedTuple, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import Float

try:
    from . import _grim_build
except ImportError:  # loaded by file path (importlib spec), not as a package
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    import _grim_build


class PRRTCResult(NamedTuple):
    """Result of pRRTC planning (host numpy arrays)."""

    solved: bool
    path: Optional[np.ndarray]
    tree_a_size: int
    tree_b_size: int
    iterations: int
    cost: float
    kernel_time_ms: Optional[float] = None
    # Raw tree data for visualization (shape: (dim, max_nodes), sliced to tree_*_size)
    tree_a_configs: Optional[Array] = None
    tree_b_configs: Optional[Array] = None
    tree_a_parents: Optional[Array] = None
    tree_b_parents: Optional[Array] = None


# Collision-checker selection passed to the CUDA kernel as ``collision_mode``.
#   "binary"             — pRRTC-style early-exit boolean check (fewest ops/config).
#   "differentiable"     — full smooth signed-distance-field sweep (no early exit).
#   "binary_coarse"      — coarse bounding-sphere pre-pass gating the fine check.
#   "binary_coarse_coop" — the coarse check split over lane-groups of the block.
#   "traced_edge"        — the whole waypoint check traced by mantis (no early exit inside a
#                          waypoint; ``edge_tier`` picks the mantis tier); unconstrained edges of the
#                          planner only, everything else checks as "binary".
_COLLISION_MODES = {
    "binary": 0,
    "differentiable": 1,
    "binary_coarse": 2,
    "binary_coarse_coop": 3,
    "traced_edge": 4,
}
# Padding of the per-problem worlds up to the batch's largest: obstacles out of reach, harmless to
# a check that reads every slot (traced_edge) as to one that stops at the problem's count.
_FAR = 1e4
_PAD = (
    [_FAR, _FAR, _FAR, 0.0],
    [_FAR] * 6 + [0.0],
    [_FAR, _FAR, _FAR, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0, -_FAR],
)
_WORLD = (("world_spheres", 4), ("world_capsules", 7), ("world_boxes", 15), ("world_halfspaces", 6))


def _resolve_collision_mode(collision_checker: str) -> int:
    """Map a ``collision_checker`` name to the planner's integer ``collision_mode``.

    Raises ValueError for unknown names, with a pointer to ``prrtc_plan_robogpu`` for
    ``"robogpu"`` (which cannot run inside the in-kernel planner)."""
    try:
        return _COLLISION_MODES[collision_checker]
    except KeyError:
        if collision_checker == "robogpu":
            raise ValueError(
                "collision_checker='robogpu' is not available in the monolithic "
                "in-kernel planner: OptiX ray-tracing cannot be invoked from "
                "inside a CUDA kernel. Use the host-driven planner instead:\n"
                "    from cuda_rrtc.jax import prrtc_plan_robogpu\n"
                "which validates edges with pyroffi's RoboGPUCollisionChecker "
                "(OptiX point-cloud BVH)."
            ) from None
        raise ValueError(
            f"collision_checker must be one of {sorted(_COLLISION_MODES)}, "
            f"got {collision_checker!r}"
        ) from None


_targets: dict[str, tuple[str, ...]] = {}


def _planner_targets(collision_context, ee_joints: tuple[int, ...], edge=None) -> tuple[str, ...]:
    """The build ``(planner, fk, tsr, cc, simplify, fast)`` for a context's robot and sphere
    model with constraint frames ``ee_joints`` (built on first use)."""
    # The per-context memo is keyed by the model's arrays (by identity) too: a context whose
    # tables are replaced in place must not reuse the old build.
    model = tuple(
        id(collision_context.get(k))
        for k in (
            "robot",
            *_grim_build.ROBOT_KEYS,
            *_grim_build.OPTIONAL_ROBOT_KEYS,
            "proof_bounds",
        )
    )
    fast_key = (ee_joints, edge, collision_context.get("resolution"), model)
    cached = collision_context.get("_prrax_targets_cache")
    if cached is not None and fast_key in cached:
        return cached[fast_key]
    h = hashlib.sha1(
        f"{id(collision_context['robot'])}{ee_joints}{edge}{collision_context.get('resolution')}".encode()
    )
    for k in _grim_build.ROBOT_KEYS:
        h.update(np.ascontiguousarray(collision_context[k]).tobytes())
    for k in _grim_build.OPTIONAL_ROBOT_KEYS:
        if k in collision_context:
            h.update(k.encode())
            h.update(np.ascontiguousarray(collision_context[k]).tobytes())
    pb = collision_context.get("proof_bounds")
    h.update(b"none" if pb is None else np.ascontiguousarray(pb, np.float32).tobytes())
    key = h.hexdigest()
    if key not in _targets:
        _targets[key] = _grim_build.planner_targets(collision_context, ee_joints, edge=edge)
    res = _targets[key]
    if cached is None:
        collision_context["_prrax_targets_cache"] = {fast_key: res}
    else:
        cached[fast_key] = res
    return res


# --- Manifold constraints (CUDA/prrtc_constraint.cuh) ---------------------------------------
_CONS_MAX, _CONS_HDR, _CONS_STRIDE = 4, 12, 28
_CONS_SIZE = _CONS_HDR + _CONS_MAX * _CONS_STRIDE
_PROJ_MODES = {"mcvamp": 0, "cprrtc": 1}


class TSRConstraint(NamedTuple):
    """Task Space Region: x = [t; log R] of ``reference^-1 * T_ee * offset^-1`` must lie in
    [lower, upper] (McVAMP's TaskSpaceConstraint). Poses are [qw, qx, qy, qz, x, y, z]."""

    ee_joint: int  # joint frame posing the end-effector link
    offset: np.ndarray  # rTe, the end-effector offset frame (7,)
    reference: np.ndarray  # wTr, the TSR reference frame in the world (7,)
    lower: np.ndarray  # (6,)
    upper: np.ndarray  # (6,)


def _unit_pose(T) -> np.ndarray:
    """[qw, qx, qy, qz, x, y, z] with a unit quaternion. The traced projection (rotation matrix) and
    the error check (quaternion product) treat a non-unit one differently: a norm off by 1e-5 let
    waypoints through at 1.015x the tolerance."""
    T = np.array(T, np.float64)
    n = np.linalg.norm(T[:4])
    if not n > 1e-6:
        raise ValueError(f"pose quaternion {T[:4]} has no direction")
    T[:4] /= n
    return T.astype(np.float32)


def make_tsr_constraint(
    robot, ee_link: str, reference, lower, upper, offset=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
) -> TSRConstraint:
    """A TSR constraint on link ``ee_link`` of a pyroffi ``robot``. Quaternions are normalised."""
    link = list(robot.links.names).index(ee_link)
    return TSRConstraint(
        int(robot.links.parent_joint_indices[link]),
        _unit_pose(offset),
        _unit_pose(reference),
        np.asarray(lower, np.float32),
        np.asarray(upper, np.float32),
    )


class ProjectionSettings(NamedTuple):
    """Projection onto the constraint manifold (defaults: McVAMP's line/plane benchmark)."""

    mode: str = "mcvamp"  # "mcvamp" two-stage particles, or "cprrtc" smoothed joint
    tol: float = 1e-3  # converged when |d| < tol for every constraint
    iters: int = 15
    damping: float = 1e-6  # LM lambda
    rate: float = 1.0  # descent rate
    max_step: float = 2.0  # a longer projection step means divergence
    perturbation: float = 0.1  # McVAMP steer-particle scale
    gap: float = 2.0  # max waypoint gap = gap * edge length / granularity
    connect_eps: float = 1e-3  # connect reached the other tree within this distance


def _se3_inv(T) -> np.ndarray:
    """Inverse of a [qw, qx, qy, qz, x, y, z] pose."""
    T = np.asarray(T, np.float64)
    w, v, t = T[0], -T[1:4], T[4:]
    # R^T t = rotation of t by the conjugate quaternion (w, v).
    t_inv = -(t + 2.0 * np.cross(v, np.cross(v, t) + w * t))
    return np.concatenate(([w], v, t_inv)).astype(np.float32)


def _pack_constraints(
    cons: list[TSRConstraint], ee_joints: tuple[int, ...], proj: ProjectionSettings
) -> np.ndarray:
    """Pack one problem's TSR constraints into the flat float32 block the planner reads.

    Layout: a ``_CONS_HDR`` header (constraint count, then the projection settings), then
    ``_CONS_STRIDE`` floats per constraint: the index of its end-effector frame within
    ``ee_joints``, the inverted offset and reference poses (7 floats each, from ``_se3_inv``),
    and the 6-D lower / upper bounds. Unused slots stay zero.
    """
    if len(cons) > _CONS_MAX:
        raise ValueError(f"at most {_CONS_MAX} constraints per problem, got {len(cons)}")
    out = np.zeros(_CONS_SIZE, np.float32)
    out[:10] = [
        len(cons),
        _PROJ_MODES[proj.mode],
        proj.tol,
        proj.iters,
        proj.damping,
        proj.rate,
        proj.max_step,
        proj.perturbation,
        proj.gap,
        proj.connect_eps,
    ]
    for c, con in enumerate(cons):
        o = _CONS_HDR + c * _CONS_STRIDE
        out[o] = ee_joints.index(con.ee_joint)
        out[o + 1 : o + 8] = _se3_inv(con.offset)
        out[o + 8 : o + 15] = _se3_inv(con.reference)
        out[o + 15 : o + 21] = con.lower
        out[o + 21 : o + 27] = con.upper
    return out


def constraint_error(
    collision_context,
    constraints: list[TSRConstraint],
    q,
    projection: ProjectionSettings = ProjectionSettings(),
    min_vals=None,
    max_vals=None,
):
    """``(err, q_proj, ok)`` at configurations ``q`` (B, dim): |d| over the constraints, and
    the planner's projection of q onto their manifold."""
    ee = tuple(sorted({c.ee_joint for c in constraints}))
    tsr = _planner_targets(collision_context, ee)[2]
    q = np.atleast_2d(np.asarray(q, np.float32))
    dim = q.shape[1]
    lo = np.asarray(-np.pi * np.ones(dim) if min_vals is None else min_vals, np.float32)
    hi = np.asarray(np.pi * np.ones(dim) if max_vals is None else max_vals, np.float32)
    err2, q_proj, ok = jax.device_get(
        _tsr_call(tsr, q.shape)(q, _pack_constraints(list(constraints), ee, projection), lo, hi)
    )
    return np.sqrt(err2), q_proj, ok.astype(bool)


def config_in_collision(
    collision_context, q, constraints: list[TSRConstraint] = (), collision_checker: str = "binary"
):
    """``(B,)`` bool: the planner build's own collision verdict at configurations ``q`` (B, dim)
    -- the exact model the planner checks edges with. ``constraints`` only selects the build
    (pass the planner's, so no second build compiles)."""
    ee = tuple(sorted({c.ee_joint for c in constraints}))
    name = _planner_targets(collision_context, ee)[3]
    q = np.atleast_2d(np.asarray(q, np.float32))
    worlds = _pack_worlds([collision_context])
    hm = _heightmap_block([collision_context])
    mode = _resolve_collision_mode(collision_checker)
    if hm is not None and mode == 4:
        raise ValueError(
            "heightmap worlds are checked by binary / differentiable / binary_coarse(_coop), not traced_edge"
        )
    hit = jax.ffi.ffi_call(name, jax.ShapeDtypeStruct((q.shape[0],), jnp.int32))(
        q,
        *worlds[:4],
        worlds[4].astype(np.float32),
        _NO_HEIGHTMAP if hm is None else hm,
        mode=np.int32(mode),
    )
    return np.asarray(hit).astype(bool)


@lru_cache(maxsize=64)
def _tsr_call(name: str, shape: tuple[int, int]):
    """Jitted FFI call of the TSR projection target ``name`` for a ``[n, dim]`` batch of
    configurations; returns ``(err2 [n], q_proj [n, dim], ok [n])``. Cached per shape."""
    return jax.jit(
        jax.ffi.ffi_call(
            name,
            (
                jax.ShapeDtypeStruct((shape[0],), jnp.float32),
                jax.ShapeDtypeStruct(shape, jnp.float32),
                jax.ShapeDtypeStruct((shape[0],), jnp.int32),
            ),
        )
    )


@lru_cache(maxsize=256)
def _compact_call(
    name: str, batch: int, dim: int, max_nodes: int, jit: bool, max_path: int, **attrs
):
    """FFI call of the compact planner target ``name``: takes the single packed input buffer
    and returns one ``[batch, 16 + max_path * dim]`` float32 block (a small per-problem result
    header followed by the traced path). Float attrs are passed as float32, the rest as int32.
    Jitted when ``jit``; cached per (shape, settings) combination."""
    out_shape = jax.ShapeDtypeStruct((batch, 16 + max_path * dim), jnp.float32)
    attrs = {k: (np.float32(v) if isinstance(v, float) else np.int32(v)) for k, v in attrs.items()}

    def call(inputs):
        return jax.ffi.ffi_call(name, out_shape)(
            inputs,
            max_nodes=np.int32(max_nodes),
            max_path=np.int32(max_path),
            batch=np.int32(batch),
            dim=np.int32(dim),
            **attrs,
        )

    return jax.jit(call) if jit else call


# Sampling sequences: pRRTC's Halton (each block a shuffled assignment of prime bases to the
# dimensions) or Cranley-Patterson-shifted Halton (shared bases, a hashed shift per block).
_SAMPLERS = {"halton": 0, "halton_cp": 1}


def _for_bounds(ctx, lo, hi):
    """The context to plan with for sampling bounds [lo, hi]: itself while they lie inside the
    joint bounds its pair proofs hold for, else a copy with the unpruned pair tables (the
    planner build refuses pruned tables outside them)."""
    pb = ctx.get("proof_bounds")
    if pb is None or (np.all(lo >= pb[0] - 1e-5) and np.all(hi <= pb[1] + 1e-5)):
        return ctx
    import warnings

    warnings.warn(
        "sampling bounds leave the robot's joint limits: planning without the joint-limit "
        "self-collision proofs (pass min_vals / max_vals within the limits to keep them)"
    )
    # A fresh view each call (the world is per call); the unpruned tables' build memo is shared
    # with every context of this model (it is keyed by the tables themselves).
    alt = {k: v for k, v in ctx.items() if k != "_prrax_targets_cache"}
    alt.update(ctx["unpruned_self_pairs"])
    alt["proof_bounds"] = alt["unpruned_self_pairs"] = None
    alt["_prrax_targets_cache"] = ctx["unpruned_self_pairs"].setdefault("_targets_memo", {})
    return alt


@lru_cache(maxsize=256)
def _planner_call(
    name: str, batch: int, dim: int, max_nodes: int, jit: bool, wps: int, max_path: int, **attrs
):
    """FFI call of the full planner target ``name``, returning every output buffer (both
    trees, sizes, flags, timing, constrained-edge waypoints, traced path); see ``shapes`` for
    the order. Jitted when ``jit``; cached per (shape, settings) combination."""
    shapes = (
        jax.ShapeDtypeStruct((batch, dim, max_nodes), jnp.float32),  # tree_a_configs
        jax.ShapeDtypeStruct((batch, dim, max_nodes), jnp.float32),  # tree_b_configs
        jax.ShapeDtypeStruct((batch, max_nodes), jnp.int32),  # tree_a_parents
        jax.ShapeDtypeStruct((batch, max_nodes), jnp.int32),  # tree_b_parents
        jax.ShapeDtypeStruct((batch, 2), jnp.int32),  # tree_sizes
        jax.ShapeDtypeStruct((batch, 2), jnp.int32),  # completed
        jax.ShapeDtypeStruct((batch, 1), jnp.int32),  # iter_count
        jax.ShapeDtypeStruct((batch, 3), jnp.int32),  # connection_info
        jax.ShapeDtypeStruct((batch, 1), jnp.int32),  # solved_flag
        jax.ShapeDtypeStruct((batch,), jnp.float32),  # kernel_time_ms
        jax.ShapeDtypeStruct((batch, wps), jnp.float32),  # edge_wps_a
        jax.ShapeDtypeStruct((batch, wps), jnp.float32),  # edge_wps_b
        jax.ShapeDtypeStruct((batch, max_path, dim), jnp.float32),  # path
        jax.ShapeDtypeStruct((batch,), jnp.int32),  # path_len
    )
    attrs = {k: (np.float32(v) if isinstance(v, float) else np.int32(v)) for k, v in attrs.items()}

    def call(*args):
        return jax.ffi.ffi_call(name, shapes)(
            *args, max_nodes=np.int32(max_nodes), batch=np.int32(batch), dim=np.int32(dim), **attrs
        )

    return jax.jit(call) if jit else call


@lru_cache(maxsize=None)
def _take_path(n: int):
    """Problem i's first n path points, as one compiled gather."""
    return jax.jit(lambda path, i: jax.lax.dynamic_index_in_dim(path, i, keepdims=False)[:n])


@lru_cache(maxsize=None)
def _take_trees(na: int, nb: int):
    """Problem i's first na / nb nodes of both trees, as one compiled gather."""

    def take(ta, tb, pa, pb, i):
        return (
            jax.lax.dynamic_index_in_dim(ta, i, keepdims=False)[:, :na],
            jax.lax.dynamic_index_in_dim(tb, i, keepdims=False)[:, :nb],
            jax.lax.dynamic_index_in_dim(pa, i, keepdims=False)[:na],
            jax.lax.dynamic_index_in_dim(pb, i, keepdims=False)[:nb],
        )

    return jax.jit(take)


def _pack_worlds(contexts) -> list[np.ndarray]:
    """Per-problem world obstacles as padded ``[batch, max_n, width]`` tensors + counts."""
    out, counts = [], np.zeros((len(contexts), 4), np.int32)
    for w, (key, width) in enumerate(_WORLD):
        arrays = [
            np.asarray(c.get(key, np.zeros((0, width))), np.float32).reshape(-1, width)
            for c in contexts
        ]
        counts[:, w] = [a.shape[0] for a in arrays]
        packed = np.tile(
            np.asarray(_PAD[w], np.float32), (len(contexts), max(counts[:, w].max(), 1), 1)
        )
        for i, a in enumerate(arrays):
            packed[i, : a.shape[0]] = a
        out.append(packed)
    return out + [counts]


_NO_HEIGHTMAP = np.zeros(9, np.float32)


def _heightmap_block(contexts) -> Optional[np.ndarray]:
    """The heightmap block every problem of a call shares (``CollisionContext::heightmap`` in CUDA:
    [has, rows, cols, cx, cy, cz, dx, dy, height_scale] + heights), or None. The block is one per call,
    not per problem: a batch with differing heightmaps raises."""
    blocks = [c.get("heightmap") for c in contexts]
    if all(b is None for b in blocks):
        return None
    first = blocks[0]
    if any(b is None or (b is not first and not np.array_equal(b, first)) for b in blocks):
        raise ValueError("every problem of a call must share one heightmap (or none)")
    return np.asarray(first, np.float32)


def _check_warps(warps_per_problem):
    """Validate ``warps_per_problem`` (the planner supports 1, 2 or 4 warps per problem)."""
    if warps_per_problem not in (1, 2, 4):
        raise ValueError(f"warps_per_problem must be 1, 2 or 4, got {warps_per_problem}")


def _solve(
    start_configs,
    goal_configs,
    contexts,
    *,
    max_iterations,
    step_size,
    num_new_samples,
    granularity,
    max_nodes,
    balance_mode,
    tree_ratio,
    dynamic_domain,
    dd_alpha,
    dd_radius,
    dd_min_radius,
    min_vals,
    max_vals,
    jit_trace,
    collision_checker,
    collision_margin,
    constraints,
    projection,
    return_trees=False,
    max_path_points=8192,
    ao_passes=0,
    cost_bound=None,
    shortcut_rounds=0,
    warps_per_problem=1,
    edge_tier=("thread", 1),
    backend="jax",
    sampler="halton_cp",
) -> list[PRRTCResult]:
    """Shared implementation of ``prrtc_plan`` and ``prrtc_plan_batch``.

    Validates the settings, picks (building on first use) the per-robot planner targets,
    packs every input into one float32 buffer and launches the planner through either the
    XLA FFI (``backend="jax"``) or the ctypes direct entry point (``backend="c"``). With
    ``ao_passes > 0`` it replans that many times, each pass bounded by the best cost so far,
    keeping each problem's cheapest path. Returns one ``PRRTCResult`` per problem.
    """
    collision_mode = _resolve_collision_mode(collision_checker)
    if any(c is None for c in contexts):
        raise ValueError(
            "collision_context is required: build it with "
            "utils.build_prrtc_collision_context(robot, robot_coll, obstacles)"
        )
    if step_size <= 0.0:
        raise ValueError("step_size must be > 0")
    _check_warps(warps_per_problem)
    # Constrained waypoints per edge, one thread each at least (PRRAX_W_MAX = 32 in CUDA).
    if granularity < 1 or (granularity & (granularity - 1)) != 0 or granularity > 32:
        raise ValueError(f"granularity must be a power of 2 <= 32, got {granularity}")
    if projection.mode not in _PROJ_MODES:
        raise ValueError(f"projection.mode must be one of {sorted(_PROJ_MODES)}")
    ee = tuple(sorted({c.ee_joint for cons in constraints for c in cons}))
    hm = _heightmap_block(contexts)
    if sampler not in _SAMPLERS:
        raise ValueError(f"sampler must be one of {sorted(_SAMPLERS)}, got {sampler!r}")
    if backend not in ("jax", "c"):
        raise ValueError(f"backend must be 'jax' or 'c', got {backend!r}")
    dim0 = np.shape(start_configs)[-1]
    lo0 = np.asarray(-np.pi * np.ones(dim0) if min_vals is None else min_vals, np.float32)
    hi0 = np.asarray(np.pi * np.ones(dim0) if max_vals is None else max_vals, np.float32)
    contexts = [_for_bounds(c, lo0, hi0) for c in contexts]

    worlds = _pack_worlds(contexts)
    if hm is not None and collision_mode == 4:
        raise ValueError(
            "heightmap worlds are checked by binary / differentiable / binary_coarse(_coop), not traced_edge"
        )
    edge = None
    if collision_mode == 4:
        tier, P = edge_tier
        if tier not in ("thread", "warp", "block"):
            raise ValueError(
                f"edge_tier: ('thread' | 'warp' | 'block', problems per warp), got {edge_tier}"
            )
        edge = (tier, int(P), int(warps_per_problem), tuple(int(w.shape[1]) for w in worlds[:4]))
    names = {_planner_targets(c, ee, edge) for c in contexts}
    if len(names) != 1:
        raise ValueError("every problem in a batch must share one robot and sphere model")
    names = names.pop()

    start_configs = np.array(start_configs, np.float32)  # copies: roots may be projected
    goal_configs = np.array(goal_configs, np.float32)
    batch, dim = start_configs.shape
    n_act = int(contexts[0]["robot"].joints.num_actuated_joints)
    if dim != n_act or goal_configs.shape[-1] != n_act:
        raise ValueError(f"configurations must have the robot's {n_act} actuated joints, got {dim}")
    min_vals = np.asarray(-np.pi * np.ones(dim) if min_vals is None else min_vals, np.float32)
    max_vals = np.asarray(np.pi * np.ones(dim) if max_vals is None else max_vals, np.float32)
    packed = np.stack([_pack_constraints(list(c), ee, projection) for c in constraints])
    wps = int(max_nodes) * (int(granularity) - 1) * dim if any(constraints) else 1
    settings = dict(
        max_iterations=int(max_iterations),
        step_size=float(step_size),
        num_new_samples=int(num_new_samples),
        balance_mode=int(balance_mode),
        tree_ratio=float(tree_ratio),
        dynamic_domain=int(bool(dynamic_domain)),
        dd_alpha=float(dd_alpha),
        dd_radius=float(dd_radius),
        dd_min_radius=float(dd_min_radius),
        granularity=int(granularity),
        collision_mode=collision_mode,
        collision_margin=float(collision_margin),
        shortcut_rounds=int(shortcut_rounds),
        num_goals=int(goal_configs.shape[1]),
        mw0=worlds[0].shape[1],
        mw1=worlds[1].shape[1],
        mw2=worlds[2].shape[1],
        mw3=worlds[3].shape[1],
        warps_per_problem=int(warps_per_problem),
        heightmap=int(hm is not None),
        sampler=_SAMPLERS[sampler],
    )

    def pack_inputs(best):
        return np.ascontiguousarray(
            np.concatenate(
                [
                    a.astype(np.float32, copy=False).ravel()
                    for a in (
                        start_configs,
                        goal_configs,
                        min_vals,
                        max_vals,
                        *worlds,
                        packed,
                        best,
                        *(() if hm is None else (hm,)),
                    )
                ]
            )
        )

    # Without trees or AO-x passes: one compact output ([batch, 16 + max_path * dim]) from the
    # same launcher, through JAX or the C entry. A path that overflows it replans with trees.
    if not return_trees and int(ao_passes) == 0:
        best = np.full(
            batch, np.finfo(np.float32).max if cost_bound is None else cost_bound, np.float32
        )
        inp = pack_inputs(best)
        if backend == "c":
            out = _grim_build.plan_direct(
                names[0],
                inp,
                batch,
                dim,
                int(max_nodes),
                int(max_path_points),
                int(any(constraints)),
                settings,
            )
        else:
            out = np.asarray(
                _compact_call(
                    names[5],
                    batch,
                    dim,
                    int(max_nodes),
                    bool(jit_trace),
                    int(max_path_points),
                    constrained=int(any(constraints)),
                    **settings,
                )(inp)
            )
        results = []
        for i in range(batch):
            row = out[i]
            solved, plen = int(row[3]) == 1, int(row[5])
            if solved and plen < 0:
                break
            path = row[16 : 16 + plen * dim].reshape(plen, dim).copy() if solved else None
            results.append(
                PRRTCResult(
                    solved=solved,
                    path=path,
                    tree_a_size=int(row[0]),
                    tree_b_size=int(row[1]),
                    iterations=int(row[2]),
                    kernel_time_ms=float(row[4]),
                    cost=float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
                    if solved
                    else float("inf"),
                )
            )
        else:
            return results

    call = _planner_call(
        names[0], batch, dim, int(max_nodes), bool(jit_trace), wps, int(max_path_points), **settings
    )

    # AO-x (MR. POP / pAORRTC): pass 0 finds any path; each further pass replans from scratch
    # for a path cheaper than the best so far (informed sampling, cost-bounded trees). A
    # problem that is unsolved, or not improved in a pass, keeps its best result.
    def run(best):
        # One host->device copy: every input in one float32 buffer (layout: PrrtcPlannerImpl).
        raw = call(pack_inputs(best))
        # Only the small outputs and the traced path leave the device (trees on request), in one
        # transfer for small batches (whole path buffers), per problem for large ones.
        small = (raw[4], raw[6], raw[7], raw[8], raw[9], raw[13])
        if batch <= 16:
            sizes, iters, conn, solved_flags, ktimes, plen, paths = jax.device_get(
                small + (raw[12],)
            )
        else:
            (sizes, iters, conn, solved_flags, ktimes, plen), paths = jax.device_get(small), None

        results = []
        for i in range(batch):
            size_a, size_b = (int(x) for x in sizes[i])
            solved = bool(solved_flags[i][0] == 1)
            trees = (None,) * 4
            if return_trees or (solved and plen[i] < 0):
                # Slices of power-of-two length: a few compiled shapes, not one per tree size.
                na, nb = (min(1 << max(n - 1, 0).bit_length(), max_nodes) for n in (size_a, size_b))
                ta_cfg, tb_cfg, ta_par, tb_par = jax.device_get(_take_trees(na, nb)(*raw[:4], i))
                trees = (ta_cfg[:, :size_a], tb_cfg[:, :size_b], ta_par[:size_a], tb_par[:size_b])
            path = None
            if solved and plen[i] > 0:
                n = int(plen[i])
                path = (
                    paths[i, :n]
                    if paths is not None
                    else np.asarray(_take_path(1 << (n - 1).bit_length())(raw[12], i))[:n]
                )
            elif solved:  # longer than the path buffer: trace it on the host
                ta_cfg, tb_cfg, ta_par, tb_par = trees
                nodes_a, nodes_b = _path_nodes(ta_par, tb_par, conn[i])
                path_a, path_b = ta_cfg[:, nodes_a].T, tb_cfg[:, nodes_b].T
                if constraints[i]:  # expand each edge's projected interior waypoints
                    W1 = int(granularity) - 1
                    wa, wb = (
                        np.asarray(_take_wps(len(n), W1, dim)(raw[k], i, np.asarray(n, np.int32)))
                        for k, n in ((10, nodes_a), (11, nodes_b))
                    )
                    path_a = np.concatenate(
                        [path_a[:1]]
                        + [
                            np.concatenate((wa[j], path_a[j : j + 1]))
                            for j in range(1, len(nodes_a))
                        ]
                    )
                    path_b = np.concatenate(
                        [
                            np.concatenate((path_b[j : j + 1], wb[j][::-1]))
                            for j in range(len(nodes_b) - 1)
                        ]
                        + [path_b[-1:]]
                    )
                path = np.concatenate((path_a, path_b))
            results.append(
                PRRTCResult(
                    solved=solved,
                    path=path,
                    tree_a_size=size_a,
                    tree_b_size=size_b,
                    iterations=int(iters[i][0]),
                    cost=float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
                    if solved
                    else float("inf"),
                    kernel_time_ms=float(
                        ktimes[i]
                    ),  # GPU time of setup + root projection + planning
                    tree_a_configs=trees[0] if return_trees else None,
                    tree_b_configs=trees[1] if return_trees else None,
                    tree_a_parents=trees[2] if return_trees else None,
                    tree_b_parents=trees[3] if return_trees else None,
                )
            )
        return results

    # cost_bound: the first run is already cost-bounded (e.g. a bound shared from an outer
    # planner's incumbent); a path is only returned if it is cheaper.
    results = run(
        np.full(batch, np.finfo(np.float32).max if cost_bound is None else cost_bound, np.float32)
    )
    for _ in range(int(ao_passes)):
        best = np.array([r.cost if r.solved else -1.0 for r in results], np.float32)
        if (best < 0).all():
            break
        for i, r in enumerate(run(best)):
            old = results[i]
            t = (old.kernel_time_ms or 0.0) + (r.kernel_time_ms or 0.0)
            results[i] = (r if r.solved and r.cost < old.cost else old)._replace(
                kernel_time_ms=t, iterations=old.iterations + r.iterations
            )
    return results


def prrtc_plan(
    start_config: Float[Array, "*batch dim"],
    goal_configs: Float[Array, "num_goals dim"],
    max_iterations: int = 1_000_000,
    step_size: float = 0.5,
    num_new_samples: int = 128,
    granularity: int = 16,
    max_nodes: int = 1_000_000,
    balance_mode: int = 1,
    tree_ratio: float = 0.5,
    dynamic_domain: bool = True,
    dd_alpha: float = 1e-4,
    dd_radius: float = 4.0,
    dd_min_radius: float = 1.0,
    min_vals: Optional[Float[Array, "dim"]] = None,
    max_vals: Optional[Float[Array, "dim"]] = None,
    collision_context: Optional[dict] = None,
    jit_trace: bool = False,
    collision_checker: str = "binary_coarse",
    collision_margin: float = 0.02,
    constraints: Sequence[TSRConstraint] = (),
    projection: ProjectionSettings = ProjectionSettings(),
    return_trees: bool = False,
    ao_passes: int = 0,
    shortcut_rounds: int = 0,
    warps_per_problem: int = 2,
    edge_tier: tuple = ("thread", 1),
    max_path_points: int = 8192,
    backend: str = "jax",
    sampler: str = "halton_cp",
) -> PRRTCResult:
    """
    Plan a path using the parallel RRTC (pRRTC) algorithm.

    Args:
        start_config: Start configuration, shape ``(dim,)`` or ``(1, dim)``.
        goal_configs: Goal configurations, shape ``(num_goals, dim)``.
        max_iterations: Maximum number of planning iterations (per block).
        step_size: Maximum extension step size.
        num_new_samples: Number of blocks, each extending toward one sample per iteration.
        granularity: Waypoints per constrained (TSR) edge. Power of 2, max 32. Unconstrained
            edges are checked at ceil(length * 32) waypoints (32 per rad), 4 threads each.
        warps_per_problem: Threads per planner block, in warps (32 threads): 1, 2 or 4. Default 2
            (fastest on the MBM and constrained benchmarks, bench_results/2026-11-17).
        edge_tier: ``(tier, problems per warp)`` of collision_checker="traced_edge": mantis's
            "thread" (P ignored), "warp" (P in 1..32) or "block" (k = warps_per_problem warps).
        max_nodes: Maximum nodes per tree.
        balance_mode: Tree balancing mode (0/1/2) matching pRRTC settings.
        tree_ratio: Balance threshold ratio used by mode 1/2.
        dynamic_domain: Enable dynamic-domain radius adaptation.
        dd_alpha, dd_radius, dd_min_radius: Dynamic-domain parameters.
        min_vals, max_vals: Sampling bounds (default ``[-pi, pi]``).
        collision_context: From ``utils.build_prrtc_collision_context(robot, robot_coll,
            obstacles)``. Its robot and sphere model select (and on first use build) the
            planner; its world obstacles are inputs of this call.
        jit_trace: Dispatch through a cached ``jax.jit`` wrapper.
        collision_checker: ``"binary"``, ``"differentiable"``, ``"binary_coarse"`` or
            ``"binary_coarse_coop"`` (see ``_COLLISION_MODES``).
        collision_margin: Safety margin (metres) for the ``"differentiable"`` checker.
        constraints: Manifold constraints (``make_tsr_constraint``, at most 4). Every edge is
            then projected onto their intersection and every projected waypoint is a tree node,
            so the path lies on the manifold at waypoint resolution. A start or goal off the
            manifold is projected onto it first (the path then starts/ends there); one that
            does not project leaves the problem unsolved.
        projection: Projection settings (``ProjectionSettings``).
        return_trees: Also return both trees (``tree_*_configs`` / ``tree_*_parents``), e.g. to
            visualize them; off by default (the path is traced on the GPU).
        shortcut_rounds: MR. POP path-simplification rounds on the GPU before the path is
            returned. Each round runs 3 sweeps of B-spline smoothing, then takes the shortest
            path through the shortcut graph between up to 64 anchor waypoints. Every change is
            validated by the planner's own connect (projected steps plus edge collision
            checks). With ``ao_passes``, each pass simplifies its path, so the next pass is
            bounded by the simplified cost.
        ao_passes: AO-x optimizing passes after the first solution (MR. POP / pAORRTC): each
            replans for a path cheaper than the best so far. ``kernel_time_ms`` and
            ``iterations`` then sum over the passes.
        max_path_points: Waypoints of the on-GPU path buffer; a longer path is traced from the
            trees on the host.
        backend: ``"jax"`` (an XLA FFI call) or ``"c"`` (the planner's C entry point,
            ``prrax_plan_direct``: no JAX dispatch, for benchmarks and latency-bound callers).
            Both run the same launcher; ``"c"`` returns no trees (``return_trees`` and
            ``ao_passes`` go through JAX).
        sampler: ``"halton_cp"`` (default: every block the same prime bases, shifted mod 1 by a
            per-block hash; on the MBM Panda set it needs fewer iterations per solve) or
            ``"halton"`` (pRRTC's: each block assigns the bases to the dimensions in its own
            shuffled order).

    Returns:
        PRRTCResult (path from start root to a goal root when solved).
    """
    start = np.atleast_2d(np.asarray(start_config, np.float32))
    if start.shape[0] != 1:
        raise ValueError("prrtc_plan takes one start; use prrtc_plan_batch for several")
    goals = np.asarray(goal_configs, np.float32).reshape(1, -1, start.shape[1])
    return _solve(
        start,
        goals,
        [collision_context],
        max_iterations=max_iterations,
        step_size=step_size,
        num_new_samples=num_new_samples,
        granularity=granularity,
        max_nodes=max_nodes,
        balance_mode=balance_mode,
        tree_ratio=tree_ratio,
        dynamic_domain=dynamic_domain,
        dd_alpha=dd_alpha,
        dd_radius=dd_radius,
        dd_min_radius=dd_min_radius,
        min_vals=min_vals,
        max_vals=max_vals,
        jit_trace=jit_trace,
        collision_checker=collision_checker,
        collision_margin=collision_margin,
        constraints=[list(constraints)],
        projection=projection,
        return_trees=return_trees,
        ao_passes=ao_passes,
        shortcut_rounds=shortcut_rounds,
        warps_per_problem=warps_per_problem,
        edge_tier=edge_tier,
        max_path_points=max_path_points,
        backend=backend,
        sampler=sampler,
    )[0]


def prrtc_plan_batch(
    start_configs: Float[Array, "batch dim"],
    goal_configs: Float[Array, "batch num_goals dim"],
    max_iterations: int = 1_000_000,
    step_size: float = 0.5,
    num_new_samples: int = 128,
    granularity: int = 16,
    max_nodes: int = 1_000_000,
    balance_mode: int = 1,
    tree_ratio: float = 0.5,
    dynamic_domain: bool = True,
    dd_alpha: float = 1e-4,
    dd_radius: float = 4.0,
    dd_min_radius: float = 1.0,
    min_vals: Optional[Float[Array, "dim"]] = None,
    max_vals: Optional[Float[Array, "dim"]] = None,
    collision_context: Optional[dict | list | tuple] = None,
    jit_trace: bool = False,
    collision_checker: str = "binary_coarse",
    collision_margin: float = 0.02,
    constraints: Sequence = (),
    projection: ProjectionSettings = ProjectionSettings(),
    return_trees: bool = False,
    ao_passes: int = 0,
    cost_bound: Optional[float] = None,
    shortcut_rounds: int = 0,
    warps_per_problem: int = 2,
    edge_tier: tuple = ("thread", 1),
    max_path_points: int = 8192,
    backend: str = "jax",
    sampler: str = "halton_cp",
) -> list[PRRTCResult]:
    """
    Plan paths for a batch of independent start/goal pairs in parallel on the GPU.

    Each problem runs on its own CUDA stream. ``goal_configs`` is ``(batch, num_goals, dim)``
    (or ``(batch, dim)`` for one goal each). ``collision_context`` is one context shared by
    every problem, or a list of ``batch`` contexts with their own world obstacles (they must
    share the robot and sphere model). ``constraints`` is one list of constraints shared by
    every problem, or a list of ``batch`` lists. All other arguments are as in ``prrtc_plan``.

    Returns:
        One ``PRRTCResult`` per problem, in order.
    """
    starts = np.atleast_2d(np.asarray(start_configs, np.float32))
    goals = np.asarray(goal_configs, np.float32)
    if goals.ndim == 2:
        goals = goals[:, None, :]
    if goals.ndim != 3 or goals.shape[0] != starts.shape[0]:
        raise ValueError(f"goal_configs must be (batch, num_goals, dim), got {goals.shape}")
    contexts = (
        list(collision_context)
        if isinstance(collision_context, (list, tuple))
        else [collision_context] * starts.shape[0]
    )
    if len(contexts) != starts.shape[0]:
        raise ValueError(f"need {starts.shape[0]} collision contexts, got {len(contexts)}")
    constraints = list(constraints)
    if not (
        constraints
        and isinstance(constraints[0], (list, tuple))
        and not isinstance(constraints[0], TSRConstraint)
    ):
        constraints = [constraints] * starts.shape[0]
    if len(constraints) != starts.shape[0]:
        raise ValueError(f"need {starts.shape[0]} constraint lists, got {len(constraints)}")
    return _solve(
        starts,
        goals,
        contexts,
        max_iterations=max_iterations,
        step_size=step_size,
        num_new_samples=num_new_samples,
        granularity=granularity,
        max_nodes=max_nodes,
        balance_mode=balance_mode,
        tree_ratio=tree_ratio,
        dynamic_domain=dynamic_domain,
        dd_alpha=dd_alpha,
        dd_radius=dd_radius,
        dd_min_radius=dd_min_radius,
        min_vals=min_vals,
        max_vals=max_vals,
        jit_trace=jit_trace,
        collision_checker=collision_checker,
        collision_margin=collision_margin,
        constraints=constraints,
        projection=projection,
        return_trees=return_trees,
        ao_passes=ao_passes,
        cost_bound=cost_bound,
        shortcut_rounds=shortcut_rounds,
        warps_per_problem=warps_per_problem,
        edge_tier=edge_tier,
        max_path_points=max_path_points,
        backend=backend,
        sampler=sampler,
    )


def _path_nodes(tree_a_parents, tree_b_parents, connection_info):
    """Node indices from the start root (tree A, index 0) to tree A's connection node, and from
    tree B's connection node to its goal root. connection_info: [node in A, node in B, tree
    expanded during connect]."""

    def walk(parents, node):
        nodes = []
        for _ in range(parents.shape[0]):
            nodes.append(node)
            parent = int(parents[node])
            if parent == node or parent < 0:
                break
            node = parent
        return nodes

    a, b = int(connection_info[0]), int(connection_info[1])
    if a < 0 or b < 0:
        return [0], []
    return walk(np.asarray(tree_a_parents), a)[::-1], walk(np.asarray(tree_b_parents), b)


@lru_cache(maxsize=None)
def _take_wps_jit(n: int, w1: int, dim: int):
    """Compiled gather of problem i's interior edge waypoints for ``n`` tree nodes, reshaped
    to ``[n, w1, dim]``. Cached per padded ``n`` (see ``_take_wps``)."""

    def take(wps, i, nodes):
        row = jax.lax.dynamic_index_in_dim(wps, i, keepdims=False)
        return row.reshape(-1, w1, dim)[nodes]

    return jax.jit(take)


def _take_wps(n: int, w1: int, dim: int):
    """Interior waypoints [n, w1, dim] of the edges into `nodes` (padded to a power of two)."""
    m = 1 << max(n - 1, 0).bit_length()
    f = _take_wps_jit(m, w1, dim)
    return lambda wps, i, nodes: f(wps, i, np.pad(nodes, (0, m - n)))[:n]


def simplify_paths(
    paths,
    collision_context,
    constraints: Sequence = (),
    *,
    rounds: int = 1,
    projection: ProjectionSettings = ProjectionSettings(),
    min_vals=None,
    max_vals=None,
    step_size: float = 0.5,
    granularity: int = 16,
    collision_checker: str = "binary_coarse",
    collision_margin: float = 0.02,
    max_path_points: Optional[int] = None,
    shortcut: bool = True,
    smooth: bool = True,
    warps_per_problem: int = 2,
):
    """MR. POP simplification (the ``shortcut_rounds`` pass) of caller-supplied paths.

    ``paths``: list of ``(n_i, dim)`` arrays (None passed through), all in one world.
    ``constraints``: one constraint list shared by every path. Each change is validated by the
    planner's own connect, exactly as on a planner path. ``shortcut`` / ``smooth`` select a
    round's parts: the shortcut graph and the B-spline smoothing sweeps. ``warps_per_problem``:
    threads per block in warps (1, 2 or 4). Returns the simplified list.
    """
    _check_warps(warps_per_problem)
    live = [i for i, p in enumerate(paths) if p is not None and len(p) > 2]
    out = [None if p is None else np.asarray(p, np.float32) for p in paths]
    if not live or rounds <= 0 or not (shortcut or smooth):
        return out
    cons = list(constraints)
    ee = tuple(sorted({c.ee_joint for c in cons}))
    name = _planner_targets(collision_context, ee)[4]
    batch, dim = len(live), out[live[0]].shape[1]
    n_max = max(len(out[i]) for i in live)
    max_path = int(max_path_points or max(1024, 1 << (2 * n_max - 1).bit_length()))
    P = np.zeros((batch, max_path, dim), np.float32)
    for b, i in enumerate(live):
        P[b, : len(out[i])] = out[i]
    lens = np.array([len(out[i]) for i in live], np.int32)
    lo = np.asarray(-np.pi * np.ones(dim) if min_vals is None else min_vals, np.float32)
    hi = np.asarray(np.pi * np.ones(dim) if max_vals is None else max_vals, np.float32)
    worlds = _pack_worlds([collision_context] * batch)
    hm = _heightmap_block([collision_context])
    if hm is not None and _resolve_collision_mode(collision_checker) == 4:
        raise ValueError(
            "heightmap worlds are checked by binary / differentiable / binary_coarse(_coop), not traced_edge"
        )
    packed = np.stack([_pack_constraints(cons, ee, projection)] * batch)
    inputs = np.concatenate(
        [
            a.astype(np.float32, copy=False).ravel()
            for a in (lo, hi, *worlds, packed, *(() if hm is None else (hm,)))
        ]
    )
    f = jax.ffi.ffi_call(
        name,
        (
            jax.ShapeDtypeStruct((batch, max_path, dim), jnp.float32),
            jax.ShapeDtypeStruct((batch,), jnp.int32),
        ),
    )
    Pn, ln = jax.device_get(
        f(
            inputs,
            P,
            lens,
            rounds=np.int32(rounds),
            step_size=np.float32(step_size),
            granularity=np.int32(granularity),
            collision_mode=np.int32(_resolve_collision_mode(collision_checker)),
            collision_margin=np.float32(collision_margin),
            batch=np.int32(batch),
            dim=np.int32(dim),
            mw0=np.int32(worlds[0].shape[1]),
            mw1=np.int32(worlds[1].shape[1]),
            mw2=np.int32(worlds[2].shape[1]),
            mw3=np.int32(worlds[3].shape[1]),
            parts=np.int32(int(shortcut) | 2 * int(smooth)),
            warps_per_problem=np.int32(warps_per_problem),
            heightmap=np.int32(hm is not None),
        )
    )
    for b, i in enumerate(live):
        out[i] = np.asarray(Pn[b, : int(ln[b])])
    return out
