"""Utilities for pRRTC problem setup and timing."""

from __future__ import annotations

import pickle
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import jax.numpy as jnp
import numpy as np

from pyroffi.collision._geometry import Box, Capsule, HalfSpace, Sphere


def load_vamp_problem(
    resource_root: Path,
    problem: str = "bookshelf_tall",
    index: int = 1,
):
    """Load a single VAMP problem dict for obstacle visualization."""
    problems_path = resource_root / "panda" / "problems.pkl"
    if not problems_path.exists():
        print(f"  VAMP problems file not found: {problems_path}")
        return None

    try:
        with open(problems_path, "rb") as f:
            data = pickle.load(f)
    except Exception as e:
        print(f"  Failed to load VAMP problems: {e}")
        return None

    problem_map = data.get("problems", {})
    if problem not in problem_map:
        print(f"  VAMP problem '{problem}' not found. Available: {list(problem_map.keys())[:5]}")
        return None

    try:
        return next(p for p in problem_map[problem] if p.get("index") == index)
    except StopIteration:
        print(f"  VAMP problem '{problem}' has no index {index}")
        return None


def _sphere_geom_to_array(sphere_geom) -> np.ndarray:
    """Convert a (possibly batched) Sphere geom to [N,4] float32 array."""
    axes = sphere_geom.get_batch_axes()
    if len(axes) == 0:
        sphere_geom = sphere_geom.broadcast_to((1,))
    elif len(axes) > 1:
        sphere_geom = sphere_geom.reshape((-1,))
    centers = np.asarray(sphere_geom.pose.translation(), dtype=np.float32)
    radii = np.asarray(sphere_geom.radius, dtype=np.float32).reshape(-1, 1)
    return np.concatenate([centers, radii], axis=-1)


def world_obstacles_to_exact(obstacles) -> dict[str, np.ndarray]:
    """Extract world obstacles in native geometry types for CUDA pRRTC."""
    spheres: list[np.ndarray] = []
    capsules: list[np.ndarray] = []
    boxes: list[np.ndarray] = []
    halfspaces: list[np.ndarray] = []

    for obs in obstacles or []:
        if isinstance(obs, Sphere):
            spheres.append(_sphere_geom_to_array(obs))
        elif isinstance(obs, Capsule):
            axes = obs.get_batch_axes()
            if len(axes) == 0:
                obs = obs.broadcast_to((1,))
            elif len(axes) > 1:
                obs = obs.reshape((-1,))
            centers = np.asarray(obs.pose.translation(), dtype=np.float32)
            axis_dir = np.asarray(obs.axis, dtype=np.float32)
            half_h = np.asarray(obs.height, dtype=np.float32).reshape(-1, 1) / 2.0
            radii = np.asarray(obs.radius, dtype=np.float32).reshape(-1, 1)
            p1 = centers - axis_dir * half_h
            p2 = centers + axis_dir * half_h
            capsules.append(np.concatenate([p1, p2, radii], axis=-1).astype(np.float32))
        elif isinstance(obs, Box):
            axes = obs.get_batch_axes()
            if len(axes) == 0:
                obs = obs.broadcast_to((1,))
            elif len(axes) > 1:
                obs = obs.reshape((-1,))
            centers = np.asarray(obs.pose.translation(), dtype=np.float32)
            rot = np.asarray(obs.pose.rotation().as_matrix(), dtype=np.float32)
            hl = np.asarray(obs.half_lengths, dtype=np.float32)
            a1 = rot[..., :, 0]
            a2 = rot[..., :, 1]
            a3 = rot[..., :, 2]
            boxes.append(np.concatenate([centers, a1, a2, a3, hl], axis=-1).astype(np.float32))
        elif isinstance(obs, HalfSpace):
            axes = obs.get_batch_axes()
            if len(axes) == 0:
                obs = obs.broadcast_to((1,))
            elif len(axes) > 1:
                obs = obs.reshape((-1,))
            normals = np.asarray(obs.normal, dtype=np.float32)
            points = np.asarray(obs.pose.translation(), dtype=np.float32)
            halfspaces.append(np.concatenate([normals, points], axis=-1).astype(np.float32))
        elif hasattr(obs, "to_trimesh"):
            spheres.append(_sphere_geom_to_array(Sphere.from_trimesh(obs.to_trimesh())))

    def _concat_or_empty(arrs, cols):
        # Stack one obstacle kind's rows, or an empty [0, cols] array when there are none.
        if arrs:
            return np.concatenate(arrs, axis=0).astype(np.float32)
        return np.zeros((0, cols), dtype=np.float32)

    ws = _concat_or_empty(spheres, 4)
    wc = _concat_or_empty(capsules, 7)
    wb = _concat_or_empty(boxes, 15)
    wh = _concat_or_empty(halfspaces, 6)

    # Sort spheres, capsules, and boxes by ascending exact distance from the world origin
    # so the CUDA kernel's triangle-inequality cutoff (|c| + r < dmin) breaks as early as possible.
    if ws.shape[0] > 1:
        d = np.maximum(0.0, np.linalg.norm(ws[:, :3], axis=1) - ws[:, 3])
        ws = ws[np.argsort(d, kind="stable")]
    if wc.shape[0] > 1:
        p1, p2, r = wc[:, :3], wc[:, 3:6], wc[:, 6]
        v = p2 - p1
        len2 = np.sum(v * v, axis=1)
        t = np.where(
            len2 > 1e-12, np.clip(-np.sum(p1 * v, axis=1) / np.maximum(len2, 1e-12), 0.0, 1.0), 0.0
        )
        closest = p1 + t[:, None] * v
        d = np.maximum(0.0, np.linalg.norm(closest, axis=1) - r)
        wc = wc[np.argsort(d, kind="stable")]
    if wb.shape[0] > 1:
        c = wb[:, :3]
        a1, a2, a3, hl = wb[:, 3:6], wb[:, 6:9], wb[:, 9:12], wb[:, 12:15]
        p1 = np.abs(np.sum(c * a1, axis=1)) - hl[:, 0]
        p2 = np.abs(np.sum(c * a2, axis=1)) - hl[:, 1]
        p3 = np.abs(np.sum(c * a3, axis=1)) - hl[:, 2]
        mq = np.stack([np.maximum(p1, 0.0), np.maximum(p2, 0.0), np.maximum(p3, 0.0)], axis=1)
        d = np.linalg.norm(mq, axis=1)
        wb = wb[np.argsort(d, kind="stable")]

    return {
        "world_spheres": ws,
        "world_capsules": wc,
        "world_boxes": wb,
        "world_halfspaces": wh,
    }


def heightmap_to_exact(hm) -> np.ndarray:
    """A pyroffi ``Heightmap`` (unbatched, axis-aligned pose) -> the prrax heightmap block, the context's
    ``"heightmap"`` entry: [1, rows, cols, cx, cy, cz, dx, dy, height_scale] + heights [rows, cols]
    (row r along +y, column c along +x, grid centred on the pose's translation, as pyroffi's
    ``Heightmap._interpolate_height_at_coords``). Collision = pyroffi's ``heightmap_sphere``: the height
    under each robot sphere's centre (bilinear) against the sphere's bottom. A sphere's horizontal extent is
    not checked, so for a 2D world of vertical walls dilate the walls by the robot radius in the map itself
    (as Anytime GTMP and ggf.movingai do)."""
    if hm.get_batch_axes():
        raise ValueError("one unbatched heightmap per context")
    rot = np.asarray(hm.pose.rotation().as_matrix(), np.float32)
    if not np.allclose(rot, np.eye(3), atol=1e-6):
        raise ValueError("prrax heightmaps must be axis-aligned (identity rotation)")
    data = np.asarray(hm.height_data, np.float32)
    rows, cols = data.shape
    c = np.asarray(hm.pose.translation(), np.float32)
    head = np.array(
        [
            1.0,
            rows,
            cols,
            c[0],
            c[1],
            c[2],
            float(hm.x_scale),
            float(hm.y_scale),
            float(hm.height_scale),
        ],
        np.float32,
    )
    return np.concatenate([head, data.ravel()])


def build_prrtc_collision_context(
    robot,
    robot_coll,
    world_obstacles,
    attached_spheres=None,
    world_mask=None,
    resolution=None,
    coarse_srdf_path=None,
    auto_coarse_srdf=True,
    sub_group_max_spheres: int = 0,
):
    """Build collision_context dict expected by cuda-rrtc/jax/prrtc.py.

    The robot and its sphere model select the planner build (baked into it); the world
    obstacles are per-call inputs. ``attached_spheres = (joint_frame, spheres [N, 4] xyz+r in
    that frame)`` adds a held object's spheres, checked against the world (not self).
    ``world_mask`` ([n_fine] bool, valid fine spheres in link order, attached last; default all): spheres checked against
    the world; the others only enter self-collision (e.g. static base spheres that touch the mounting surface).
    ``resolution``: edge waypoints per unit of configuration distance (a build option, default 32 = VAMP's
    per radian); prismatic robots in metres need more (e.g. 128: 8 mm, Anytime GTMP's 2D check spacing).
    ``coarse_srdf_path``: optional path (or XML string) to a COARSE SRDF. Every fine sphere pair is gated by
    its link pair's coarse bounding spheres; a coarse pair is dropped only when none of its fine pairs can
    collide (fine SRDF, or the proofs below), so an entry for a pair with live fine pairs changes nothing
    (a warning lists such entries).
    ``auto_coarse_srdf``: when True (default), drop link/sphere pairs proven unable to collide within the
    robot's joint limits (conservative kinematic-chain interval/Lipschitz bounds; generic for any URDF).
    The proofs hold only inside those limits: a plan that samples outside them (e.g. the default
    [-pi, pi] bounds on a joint with tighter limits) uses the unpruned pair tables instead.
    """
    sphere_local_full = np.asarray(robot_coll.coll.pose.translation(), dtype=np.float32)
    sphere_radius_full = np.asarray(robot_coll.coll.radius, dtype=np.float32)
    n_links, n_spheres_per_link = sphere_radius_full.shape
    valid = sphere_radius_full > 0.0

    link_ids = np.broadcast_to(
        np.arange(n_links, dtype=np.int32)[:, None],
        (n_links, n_spheres_per_link),
    )
    raw_link_per_sphere = link_ids[valid]  # raw link id per valid fine sphere
    local_per_sphere = sphere_local_full[valid]  # [n_valid, 3]
    radius_per_sphere = sphere_radius_full[valid]  # [n_valid]

    parent_joint_indices = np.asarray(robot.links.parent_joint_indices, dtype=np.int32)
    joint_per_sphere = parent_joint_indices[raw_link_per_sphere]  # FK frame per fine sphere
    if attached_spheres is not None:
        frame, att = attached_spheres[0], np.asarray(attached_spheres[1], dtype=np.float32)
        joint_per_sphere = np.concatenate((joint_per_sphere, np.full(len(att), frame, np.int32)))
        local_per_sphere = np.concatenate((local_per_sphere, att[:, :3]))
        radius_per_sphere = np.concatenate((radius_per_sphere, att[:, 3]))

    world = (
        np.ones(len(radius_per_sphere), bool)
        if world_mask is None
        else np.asarray(world_mask, bool)
    )

    # --- Group fine spheres by FK frame and sort so each group is contiguous. ---
    # The CUDA planner can then gate the fine check on a per-group "dirty" flag set by a
    # coarse bounding-sphere pre-pass (one coarse sphere per group). Sorting by joint frame
    # keeps each group's fine spheres in a single [offset[k], offset[k+1]) range.
    order = np.argsort(joint_per_sphere, kind="stable")
    sphere_link_idx = joint_per_sphere[order].astype(np.int32)
    sphere_local = local_per_sphere[order].astype(np.float32)
    sphere_radius = radius_per_sphere[order].astype(np.float32)

    # New (sorted) fine index for each old valid-sphere position, for remapping self-pairs.
    new_index_of_old = np.empty(order.shape[0], dtype=np.int32)
    new_index_of_old[order] = np.arange(order.shape[0], dtype=np.int32)

    # Contiguous group boundaries → one coarse bounding sphere per group.
    if sphere_link_idx.shape[0] > 0:
        boundaries = np.flatnonzero(np.diff(sphere_link_idx)) + 1
        group_starts = np.concatenate(([0], boundaries))
        group_ends = np.concatenate((boundaries, [sphere_link_idx.shape[0]]))
    else:
        group_starts = np.zeros((0,), dtype=np.int64)
        group_ends = np.zeros((0,), dtype=np.int64)

    sphere_world = world[order].astype(np.int32)
    coarse_world = np.array(
        [sphere_world[s:e].any() for s, e in zip(group_starts, group_ends)], np.int32
    )
    coarse_sphere_link_idx = sphere_link_idx[group_starts].astype(np.int32)
    fine_link_offsets = np.concatenate((group_starts, [sphere_link_idx.shape[0]])).astype(np.int32)

    coarse_sphere_local = np.zeros((group_starts.shape[0], 3), dtype=np.float32)
    coarse_sphere_radius = np.zeros((group_starts.shape[0],), dtype=np.float32)
    for k, (s, e) in enumerate(zip(group_starts, group_ends)):
        locs = sphere_local[s:e]
        rads = sphere_radius[s:e]
        # AABB-center bounding sphere that *encloses* every fine sphere in the group, so a
        # coarse "clear" provably implies a fine "clear" (sound culling).
        c = 0.5 * (locs.min(axis=0) + locs.max(axis=0))
        coarse_sphere_local[k] = c
        coarse_sphere_radius[k] = float(np.max(np.linalg.norm(locs - c, axis=1) + rads))

    # Optional intra-link intermediate bounding-sphere groups (off by default: sub_group_max_spheres=0).
    # For any link group with > sub_group_max_spheres fine spheres, clusters its fine spheres along
    # the longest AABB axis into contiguous sub-groups of size <= sub_group_max_spheres, each enclosed
    # by a conservative bounding sphere (radius = max member far edge + 1e-5f).
    sub_group_ranges = np.zeros((group_starts.shape[0], 2), dtype=np.int32)
    sub_group_fine_ranges: list[tuple[int, int]] = []
    sub_group_bs: list[list[float]] = []
    if sub_group_max_spheres > 0 and group_starts.shape[0] > 0:
        for k, (s, e) in enumerate(zip(group_starts, group_ends)):
            cnt = int(e - s)
            if cnt > sub_group_max_spheres:
                locs = sphere_local[s:e]
                # Sort along principal axis (longest AABB extent) for tight spatial clusters
                axis = int(np.argmax(locs.max(axis=0) - locs.min(axis=0)))
                perm_k = np.argsort(locs[:, axis], kind="stable")
                # Apply permutation in-place to fine arrays and remap new_index_of_old
                old_slice = order[s:e].copy()
                order[s:e] = old_slice[perm_k]
                sphere_link_idx[s:e] = sphere_link_idx[s:e][perm_k]
                sphere_local[s:e] = sphere_local[s:e][perm_k]
                sphere_radius[s:e] = sphere_radius[s:e][perm_k]
                sphere_world[s:e] = sphere_world[s:e][perm_k]
                new_index_of_old[order[s:e]] = np.arange(s, e, dtype=np.int32)

                n_sg = (cnt + sub_group_max_spheres - 1) // sub_group_max_spheres
                sg_start = len(sub_group_fine_ranges)
                for g in range(n_sg):
                    gs = int(s + (g * cnt) // n_sg)
                    ge = int(s + ((g + 1) * cnt) // n_sg)
                    glocs = sphere_local[gs:ge]
                    grads = sphere_radius[gs:ge]
                    gc = 0.5 * (glocs.min(axis=0) + glocs.max(axis=0))
                    gr = float(np.max(np.linalg.norm(glocs - gc, axis=1) + grads)) + 1e-5
                    sub_group_fine_ranges.append((gs, ge))
                    sub_group_bs.append(
                        [
                            float(coarse_sphere_link_idx[k]),
                            float(gc[0]),
                            float(gc[1]),
                            float(gc[2]),
                            gr,
                        ]
                    )
                sub_group_ranges[k] = (sg_start, len(sub_group_fine_ranges))

    sub_group_fine_ranges_arr = (
        np.asarray(sub_group_fine_ranges, dtype=np.int32)
        if sub_group_fine_ranges
        else np.zeros((0, 2), dtype=np.int32)
    )
    sub_group_bs_arr = (
        np.asarray(sub_group_bs, dtype=np.float32)
        if sub_group_bs
        else np.zeros((0, 5), dtype=np.float32)
    )

    group_of_joint = {int(j): k for k, j in enumerate(coarse_sphere_link_idx)}

    # --- Two-level self-collision: coarse link pairs gate their fine sphere pairs ---
    from ._self_collision import generate_coarse_srdf, parse_srdf_disabled_pairs

    provably_sep: dict[tuple[int, int], np.ndarray] = {}
    coarse_srdf_stats: dict[str, int] | None = None
    if auto_coarse_srdf:
        gen = generate_coarse_srdf(robot, robot_coll)
        provably_sep = gen["provably_separated_fine"]
        coarse_srdf_stats = gen["stats"]

    flat_index = np.full((n_links, n_spheres_per_link), -1, dtype=np.int32)
    flat_index[valid] = new_index_of_old[
        : int(valid.sum())
    ]  # raw (link, slot) -> NEW sorted fine index (attached spheres come last)
    link_names = list(robot.links.names)

    def pair_tables(prove: bool) -> dict[str, np.ndarray]:
        """Fine self pairs grouped by coarse link pair ([start, end) ranges), each gated by the
        coarse pair's bounding spheres. With ``prove``, fine pairs proven unable to collide within
        the joint limits are dropped (and a link pair with none left)."""
        blocks, coarse, ranges, bs_a, bs_b, tight = [], [], [], [], [], []
        cursor = 0
        for li, lj in zip(np.asarray(robot_coll.active_idx_i), np.asarray(robot_coll.active_idx_j)):
            li, lj = int(li), int(lj)
            a = flat_index[li][flat_index[li] >= 0]
            b = flat_index[lj][flat_index[lj] >= 0]
            if a.size == 0 or b.size == 0:
                continue
            gi = group_of_joint.get(int(parent_joint_indices[li]), -1)
            gj = group_of_joint.get(int(parent_joint_indices[lj]), -1)
            if gi < 0 or gj < 0:
                continue
            prov = provably_sep.get((li, lj)) if prove else None
            if prov is not None and prov.shape == (a.size, b.size):
                if prov.all():
                    continue  # no pair between the links can touch: the coarse pair goes too
                ii, jj = np.nonzero(~prov)
                block = np.stack([a[ii], b[jj]], axis=-1).astype(np.int32)
            else:
                block = (
                    np.stack(np.meshgrid(a, b, indexing="ij"), axis=-1)
                    .reshape(-1, 2)
                    .astype(np.int32)
                )
            blocks.append(block)
            coarse.append((gi, gj))
            ranges.append((cursor, cursor + block.shape[0]))
            cursor += block.shape[0]
            # Tight bounding spheres around only this pair's remaining fine spheres
            ua, ub = np.unique(block[:, 0]), np.unique(block[:, 1])
            ca = 0.5 * (sphere_local[ua].min(axis=0) + sphere_local[ua].max(axis=0))
            rad_a = (
                float(np.max(np.linalg.norm(sphere_local[ua] - ca, axis=1) + sphere_radius[ua]))
                + 1e-5
            )
            cb = 0.5 * (sphere_local[ub].min(axis=0) + sphere_local[ub].max(axis=0))
            rad_b = (
                float(np.max(np.linalg.norm(sphere_local[ub] - cb, axis=1) + sphere_radius[ub]))
                + 1e-5
            )
            tight.append(
                int(
                    rad_a < float(coarse_sphere_radius[gi]) - 1e-4
                    or rad_b < float(coarse_sphere_radius[gj]) - 1e-4
                )
            )
            bs_a.append([float(coarse_sphere_link_idx[gi]), *map(float, ca), rad_a])
            bs_b.append([float(coarse_sphere_link_idx[gj]), *map(float, cb), rad_b])

        def arr(x, width, dtype):
            # Flat list -> [rows, width] array (empty [0, width] when there are no rows).
            return np.asarray(x, dtype).reshape(-1, width) if x else np.zeros((0, width), dtype)

        return {
            "self_pairs": np.concatenate(blocks).astype(np.int32)
            if blocks
            else np.zeros((0, 2), np.int32),
            "coarse_self_pairs": arr(coarse, 2, np.int32),
            "self_pair_ranges": arr(ranges, 2, np.int32),
            "self_pair_bs_a": arr(bs_a, 5, np.float32),
            "self_pair_bs_b": arr(bs_b, 5, np.float32),
            "self_pair_has_tight": np.asarray(tight, np.int32).reshape(-1),
        }

    pruned = pair_tables(prove=True)
    unpruned = pair_tables(prove=False) if provably_sep else pruned

    if coarse_srdf_path is not None:
        # A coarse pair is only ever dropped when no fine pair under it can collide (fine SRDF
        # or proof); a coarse SRDF entry for a pair with live fine pairs cannot hide them -- the
        # coarse check then still gates them -- so such entries change nothing.
        live = {
            frozenset((link_names[int(i)], link_names[int(j)]))
            for i, j in zip(
                np.asarray(robot_coll.active_idx_i), np.asarray(robot_coll.active_idx_j)
            )
        }
        ignored = sorted(
            tuple(sorted(p)) for p in parse_srdf_disabled_pairs(coarse_srdf_path) & live
        )
        if ignored:
            import warnings

            warnings.warn(
                f"coarse_srdf_path: {len(ignored)} link pair(s) still have fine pairs that can "
                f"collide and stay checked: {ignored[:5]}{' ...' if len(ignored) > 5 else ''}"
            )

    # The joint bounds the proofs hold for: the planner may use the pruned tables only while it
    # samples (and projects) inside them. Continuous revolute joints (no finite limits) cover the
    # whole circle, so any value is inside.
    lim_lo = np.asarray(robot.joints.lower_limits, np.float64)
    lim_hi = np.asarray(robot.joints.upper_limits, np.float64)
    proof_bounds = (
        np.where(np.isfinite(lim_lo), lim_lo, -np.inf).astype(np.float32),
        np.where(np.isfinite(lim_hi), lim_hi, np.inf).astype(np.float32),
    )

    world_geom = world_obstacles_to_exact(world_obstacles)

    return {
        "robot": robot,
        "sphere_link_idx": sphere_link_idx,
        "sphere_local": sphere_local,
        "sphere_radius": sphere_radius,
        **pruned,
        # Coarse→fine culling tensors (optional; planner falls back to a flat sweep if absent)
        "coarse_sphere_link_idx": coarse_sphere_link_idx,
        "coarse_sphere_local": coarse_sphere_local,
        "coarse_sphere_radius": coarse_sphere_radius,
        "fine_link_offsets": fine_link_offsets,
        "sub_group_ranges": sub_group_ranges,
        "sub_group_fine_ranges": sub_group_fine_ranges_arr,
        "sub_group_bs": sub_group_bs_arr,
        "coarse_srdf_stats": coarse_srdf_stats,
        # Pair tables without the joint-limit proofs, and the bounds the proofs hold for
        # (prrtc._for_bounds swaps the tables when a call samples outside them).
        "unpruned_self_pairs": unpruned if unpruned is not pruned else None,
        "proof_bounds": proof_bounds if unpruned is not pruned else None,
        "sphere_world": sphere_world,  # 0: self-collision only
        "resolution": resolution,  # None: the build default (32 per unit)
        "coarse_world": coarse_world,
        **world_geom,
    }


def config_collision_report(robot, robot_coll, cfg, world_obstacles):
    """Collision report for a single configuration."""
    q_jax = jnp.asarray(cfg, dtype=jnp.float32)
    min_self = float(np.min(np.asarray(robot_coll.compute_self_collision_distance(robot, q_jax))))
    min_world = np.inf
    for obs in world_obstacles or []:
        world_d = robot_coll.compute_world_collision_distance(robot, q_jax, obs)
        min_world = min(min_world, float(np.min(np.asarray(world_d))))
    min_margin = min(min_self, min_world)
    return {
        "min_self": min_self,
        "min_world": min_world,
        "min_margin": min_margin,
        "collision_free": bool(min_margin > 0.0),
    }


def repair_collision_config(robot, robot_coll, cfg, lo, hi, world_obstacles, rng):
    """Try local then global random repair for a collision-free configuration."""
    base = np.asarray(cfg, dtype=np.float32)
    span = (hi - lo).astype(np.float32)

    for scale in (0.01, 0.03, 0.08):
        for _ in range(400):
            candidate = np.clip(base + rng.normal(0.0, scale * span), lo, hi)
            report = config_collision_report(robot, robot_coll, candidate, world_obstacles)
            if report["collision_free"]:
                return jnp.asarray(candidate, dtype=jnp.float32), report

    for _ in range(1500):
        candidate = rng.uniform(lo, hi).astype(np.float32)
        report = config_collision_report(robot, robot_coll, candidate, world_obstacles)
        if report["collision_free"]:
            return jnp.asarray(candidate, dtype=jnp.float32), report

    return None, None


def synchronize_prrtc_result(result: Any) -> None:
    """Block until all JAX arrays inside a PRRTCResult are ready."""
    for name in (
        "path",
        "tree_a_configs",
        "tree_b_configs",
        "tree_a_parents",
        "tree_b_parents",
    ):
        value = getattr(result, name, None)
        if value is not None and hasattr(value, "block_until_ready"):
            value.block_until_ready()


def synchronize_prrtc_results(results: list[Any]) -> None:
    """Block until all JAX arrays across a list of PRRTCResult are ready."""
    for result in results:
        synchronize_prrtc_result(result)


def timed_prrtc_solve(callable_fn, *args, **kwargs):
    """Measure solve wall time including GPU kernel completion."""
    t0_ns = perf_counter_ns()
    result = callable_fn(*args, **kwargs)
    synchronize_prrtc_result(result)
    elapsed_ms = (perf_counter_ns() - t0_ns) / 1e6
    return result, elapsed_ms


def timed_prrtc_solve_batch(callable_fn, *args, **kwargs):
    """Measure batched solve wall time including GPU kernel completion."""
    t0_ns = perf_counter_ns()
    results = callable_fn(*args, **kwargs)
    synchronize_prrtc_results(results)
    elapsed_ms = (perf_counter_ns() - t0_ns) / 1e6
    return results, elapsed_ms
