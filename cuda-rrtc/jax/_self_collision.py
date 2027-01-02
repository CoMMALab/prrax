"""Two-level coarse/fine self-collision SRDF parsing, consistency enforcement, and provable
kinematic-chain Lipschitz/interval coarse-SRDF generator (robot-agnostic, works for any URDF)."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Convert [qw, qx, qy, qz] quaternion to 3x3 float64 rotation matrix."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rot_axis_batch(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rodrigues rotation matrices (N, 3, 3) for unit `axis` (3,) and `angle` (N,)."""
    c = np.cos(angle)
    s = np.sin(angle)
    t = 1.0 - c
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    R = np.empty((angle.shape[0], 3, 3), dtype=np.float64)
    R[:, 0, 0] = t * x * x + c
    R[:, 0, 1] = t * x * y - s * z
    R[:, 0, 2] = t * x * z + s * y
    R[:, 1, 0] = t * x * y + s * z
    R[:, 1, 1] = t * y * y + c
    R[:, 1, 2] = t * y * z - s * x
    R[:, 2, 0] = t * x * z - s * y
    R[:, 2, 1] = t * y * z + s * x
    R[:, 2, 2] = t * z * z + c
    return R


def parse_srdf_disabled_pairs(srdf: str | Path) -> set[frozenset[str]]:
    """Parse <disable_collisions link1="..." link2="..."/> pairs from an SRDF file path or XML string.
    Parsed identically to pyroffi's fine SRDF loader."""
    text = str(srdf)
    if text.lstrip().startswith("<"):
        root = ET.fromstring(text)
    else:
        root = ET.parse(text).getroot()
    disabled: set[frozenset[str]] = set()
    for elem in root.findall("disable_collisions"):
        l1 = elem.get("link1")
        l2 = elem.get("link2")
        if l1 and l2:
            disabled.add(frozenset((l1, l2)))
    return disabled


def _extract_robot_kinematics(robot) -> dict[str, Any]:
    """Extract fixed parent transforms, twists, joint tree, and actuated limits from pk.Robot."""
    pt = np.asarray(robot.joints.parent_transforms, dtype=np.float64)  # (J, 7) wxyz_xyz
    tw = np.asarray(robot.joints.twists, dtype=np.float64)  # (J, 6) [v, w]
    parents = np.asarray(robot.joints.parent_indices, dtype=np.int32)
    act_idx = np.asarray(robot.joints.actuated_indices, dtype=np.int32)
    mimic_act = np.asarray(robot.joints.mimic_act_indices, dtype=np.int32)
    mimic_mul = np.asarray(robot.joints.mimic_multiplier, dtype=np.float64)
    mimic_off = np.asarray(robot.joints.mimic_offset, dtype=np.float64)
    lo = np.asarray(robot.joints.lower_limits, dtype=np.float64)
    hi = np.asarray(robot.joints.upper_limits, dtype=np.float64)
    link_pj = np.asarray(robot.links.parent_joint_indices, dtype=np.int32)

    J = len(parents)
    R0 = (
        np.stack([_quat_to_rot(pt[j, :4]) for j in range(J)], axis=0)
        if J > 0
        else np.zeros((0, 3, 3))
    )
    t0 = pt[:, 4:7].copy() if J > 0 else np.zeros((0, 3))

    # Classify each joint: 'revolute', 'prismatic', or 'fixed'
    jtype = []
    axis = np.zeros((J, 3), dtype=np.float64)
    for j in range(J):
        w = tw[j, 3:6]
        v = tw[j, 0:3]
        wn = float(np.linalg.norm(w))
        vn = float(np.linalg.norm(v))
        if wn > 0.5:
            jtype.append("revolute")
            axis[j] = w / wn
        elif vn > 0.5:
            jtype.append("prismatic")
            axis[j] = v / vn
        else:
            jtype.append("fixed")

    # Map each joint to its controlling actuated index (direct or via mimic)
    ctrl_act = np.full(J, -1, dtype=np.int32)
    ctrl_mul = np.ones(J, dtype=np.float64)
    ctrl_off = np.zeros(J, dtype=np.float64)
    for j in range(J):
        if act_idx[j] >= 0:
            ctrl_act[j] = act_idx[j]
        elif mimic_act[j] >= 0:
            ctrl_act[j] = mimic_act[j]
            ctrl_mul[j] = mimic_mul[j]
            ctrl_off[j] = mimic_off[j]

    return dict(
        R0=R0,
        t0=t0,
        parents=parents,
        jtype=jtype,
        axis=axis,
        ctrl_act=ctrl_act,
        ctrl_mul=ctrl_mul,
        ctrl_off=ctrl_off,
        lo=lo,
        hi=hi,
        link_pj=link_pj,
        link_names=list(robot.links.names),
    )


def _joint_chain(kin: dict[str, Any], link_idx: int) -> list[int]:
    """Ordered list of joint indices from root to link_idx's parent joint."""
    j = int(kin["link_pj"][link_idx])
    ch = []
    while j >= 0:
        ch.append(j)
        j = int(kin["parents"][j])
    ch.reverse()
    return ch


def _eval_joint_chain(
    kin: dict[str, Any], chain: list[int], q_vals: np.ndarray, act_to_col: dict[int, int]
):
    """Evaluate (R, p) of `chain` at batch `q_vals` (N, m) in the LCA frame."""
    N = q_vals.shape[0]
    R = np.broadcast_to(np.eye(3, dtype=np.float64), (N, 3, 3)).copy()
    p = np.zeros((N, 3), dtype=np.float64)
    R0, t0 = kin["R0"], kin["t0"]
    jtype, axis = kin["jtype"], kin["axis"]
    ctrl_act, ctrl_mul, ctrl_off = kin["ctrl_act"], kin["ctrl_mul"], kin["ctrl_off"]
    for j in chain:
        p = p + np.einsum("nij,j->ni", R, t0[j])
        R = np.einsum("nij,jk->nik", R, R0[j])
        a = int(ctrl_act[j])
        if a >= 0 and jtype[j] != "fixed":
            q = q_vals[:, act_to_col[a]] * ctrl_mul[j] + ctrl_off[j]
            if jtype[j] == "revolute":
                Rj = _rot_axis_batch(axis[j], q)
                R = np.einsum("nij,njk->nik", R, Rj)
            elif jtype[j] == "prismatic":
                p = p + np.einsum("nij,j->ni", R, axis[j]) * q[:, None]
    return R, p


def _chain_reach_sphere(
    kin: dict[str, Any], chain: list[int], centers: np.ndarray, radii: np.ndarray
):
    """Exact conservative reachability sphere (anchor_in_LCA, max_radius) for all spheres on `chain`.
    Every point on every sphere on `chain` is guaranteed to lie within `max_radius` of `anchor_in_LCA`
    for ALL joint angles in [lo, hi]."""
    R = np.eye(3, dtype=np.float64)
    p = np.zeros(3, dtype=np.float64)
    R0, t0 = kin["R0"], kin["t0"]
    jtype = kin["jtype"]
    ctrl_act, ctrl_mul, ctrl_off = kin["ctrl_act"], kin["ctrl_mul"], kin["ctrl_off"]
    lo, hi = kin["lo"], kin["hi"]

    # Walk fixed prefix until the first movable joint
    first_mov = len(chain)
    for idx, j in enumerate(chain):
        p = p + R @ t0[j]
        R = R @ R0[j]
        if int(ctrl_act[j]) >= 0 and jtype[j] != "fixed":
            first_mov = idx
            break

    if first_mov == len(chain):
        # Entire chain is rigid in LCA frame!
        w = p[None, :] + centers @ R.T
        c_mid = 0.5 * (w.min(axis=0) + w.max(axis=0))
        r_max = float(np.max(np.linalg.norm(w - c_mid[None, :], axis=1) + radii))
        return c_mid, r_max

    # Remaining segments from first movable joint onward: upper bound by sum of translation norms
    # + prismatic travel + max sphere extent from link origin.
    rem_len = 0.0
    for idx in range(first_mov, len(chain)):
        j = chain[idx]
        if idx > first_mov:
            rem_len += float(np.linalg.norm(t0[j]))
        a = int(ctrl_act[j])
        if a >= 0 and jtype[j] == "prismatic":
            q_lo = lo[a] * ctrl_mul[j] + ctrl_off[j]
            q_hi = hi[a] * ctrl_mul[j] + ctrl_off[j]
            if not (np.isfinite(q_lo) and np.isfinite(q_hi)):
                return p, float("inf")
            rem_len += max(abs(q_lo), abs(q_hi))
    sph_ext = float(np.max(np.linalg.norm(centers, axis=1) + radii))
    return p, rem_len + sph_ext


def _prove_link_pair_separated(
    kin: dict[str, Any],
    li: int,
    lj: int,
    ci: np.ndarray,
    ri: np.ndarray,
    cj: np.ndarray,
    rj: np.ndarray,
    max_iters: int = 48,
    max_boxes: int = 2048,
) -> np.ndarray:
    """Return bool array (len(ri), len(rj)): True iff fine sphere pair (a, b) is 100%
    mathematically proven unable to collide within joint limits (conservative; never drops
    a pair unless strictly proven)."""
    A, B = len(ri), len(rj)
    ch_i = _joint_chain(kin, li)
    ch_j = _joint_chain(kin, lj)
    # Strip common prefix (LCA)
    k = 0
    while k < len(ch_i) and k < len(ch_j) and ch_i[k] == ch_j[k]:
        k += 1
    ch_i = ch_i[k:]
    ch_j = ch_j[k:]

    # 1. Fast O(1) exact kinematic-chain reachability-sphere test in LCA frame.
    anc_i, rad_i = _chain_reach_sphere(kin, ch_i, ci, ri)
    anc_j, rad_j = _chain_reach_sphere(kin, ch_j, cj, rj)
    if np.isfinite(rad_i) and np.isfinite(rad_j):
        if float(np.linalg.norm(anc_i - anc_j)) > rad_i + rad_j + 1e-5:
            return np.ones((A, B), dtype=bool)

    # Collect distinct actuated joint indices affecting ch_i or ch_j
    act_list: list[int] = []
    act_to_col: dict[int, int] = {}
    ctrl_act = kin["ctrl_act"]
    jtype = kin["jtype"]
    for j in ch_i + ch_j:
        a = int(ctrl_act[j])
        if a >= 0 and jtype[j] != "fixed" and a not in act_to_col:
            act_to_col[a] = len(act_list)
            act_list.append(a)
    m = len(act_list)

    if m == 0:
        q0 = np.zeros((1, 0), dtype=np.float64)
        Ri, pi = _eval_joint_chain(kin, ch_i, q0, act_to_col)
        Rj, pj = _eval_joint_chain(kin, ch_j, q0, act_to_col)
        wi = pi[0] + ci @ Ri[0].T
        wj = pj[0] + cj @ Rj[0].T
        d = np.linalg.norm(wi[:, None, :] - wj[None, :, :], axis=-1) - (ri[:, None] + rj[None, :])
        return d > 1e-5

    # Joint limits (handle continuous/unbounded conservatively)
    lo = np.empty(m, dtype=np.float64)
    hi = np.empty(m, dtype=np.float64)
    for col, a in enumerate(act_list):
        la, ha = float(kin["lo"][a]), float(kin["hi"][a])
        if not (np.isfinite(la) and np.isfinite(ha)):
            # Check if only revolute joints use this actuated index
            uses_pris = any(jtype[j] == "prismatic" and int(ctrl_act[j]) == a for j in ch_i + ch_j)
            if uses_pris:
                return np.zeros((A, B), dtype=bool)
            la, ha = -np.pi, np.pi
        lo[col], hi[col] = min(la, ha), max(la, ha)

    # Exact Lipschitz constants for each actuated column:
    # For a sphere at local offset c on side S, ||dp_S / dq_col|| <= sum over joints j on side S
    # controlled by col of |ctrl_mul[j]| * (1.0 if prismatic else (suffix_t_norm + prismatic_max + ||c||)).
    t0 = kin["t0"]
    ctrl_mul, ctrl_off = kin["ctrl_mul"], kin["ctrl_off"]
    L_base = np.zeros(m, dtype=np.float64)
    L_ri_coeff = np.zeros(m, dtype=np.float64)
    L_rj_coeff = np.zeros(m, dtype=np.float64)

    def _accum_chain_lipschitz(chain: list[int], coeff_arr: np.ndarray):
        """Add one chain's per-joint Lipschitz bounds: into ``L_base`` the displacement a unit
        joint motion can cause at the chain end, and into ``coeff_arr`` the revolute-joint
        coefficient that is later scaled by the sphere's offset from the link."""
        # Suffix upper bound on distance from joint j's origin to end of chain
        n_c = len(chain)
        seg = np.zeros(n_c, dtype=np.float64)
        for idx, j in enumerate(chain):
            seg[idx] = float(np.linalg.norm(t0[j]))
            a = int(ctrl_act[j])
            if a >= 0 and jtype[j] == "prismatic":
                q_lo = lo[act_to_col[a]] * ctrl_mul[j] + ctrl_off[j]
                q_hi = hi[act_to_col[a]] * ctrl_mul[j] + ctrl_off[j]
                seg[idx] += max(abs(q_lo), abs(q_hi))
        for idx, j in enumerate(chain):
            a = int(ctrl_act[j])
            if a < 0 or jtype[j] == "fixed":
                continue
            col = act_to_col[a]
            mul = abs(float(ctrl_mul[j]))
            if jtype[j] == "prismatic":
                L_base[col] += mul * 1.0
            else:
                suffix = float(seg[idx + 1 :].sum()) if idx + 1 < n_c else 0.0
                L_base[col] += mul * suffix
                coeff_arr[col] += mul

    _accum_chain_lipschitz(ch_i, L_ri_coeff)
    _accum_chain_lipschitz(ch_j, L_rj_coeff)

    # 2. Coarse link-level branch-and-bound first (proves whole link pair in a few boxes if separated)
    cbi = 0.5 * (ci.min(axis=0) + ci.max(axis=0))
    rbi = float(np.max(np.linalg.norm(ci - cbi, axis=1) + ri))
    cbj = 0.5 * (cj.min(axis=0) + cj.max(axis=0))
    rbj = float(np.max(np.linalg.norm(cj - cbj, axis=1) + rj))
    L_coarse = (
        L_base + L_ri_coeff * float(np.linalg.norm(cbi)) + L_rj_coeff * float(np.linalg.norm(cbj))
    )

    boxes_lo = lo[None, :].copy()
    boxes_hi = hi[None, :].copy()
    for _ in range(max_iters):
        if len(boxes_lo) == 0:
            return np.ones((A, B), dtype=bool)
        mid = 0.5 * (boxes_lo + boxes_hi)
        h = 0.5 * (boxes_hi - boxes_lo)
        Ri, pi = _eval_joint_chain(kin, ch_i, mid, act_to_col)
        Rj, pj = _eval_joint_chain(kin, ch_j, mid, act_to_col)
        wi = pi + np.einsum("nij,j->ni", Ri, cbi)
        wj = pj + np.einsum("nij,j->ni", Rj, cbj)
        d = np.linalg.norm(wi - wj, axis=1) - (rbi + rbj)
        slack = h @ L_coarse + 1e-5
        keep = d <= slack
        if not np.any(keep):
            return np.ones((A, B), dtype=bool)
        boxes_lo = boxes_lo[keep]
        boxes_hi = boxes_hi[keep]
        h = h[keep]
        if len(boxes_lo) * 2 > max_boxes:
            break
        split_d = np.argmax(h * L_coarse[None, :], axis=1)
        idx = np.arange(len(boxes_lo))
        m_val = 0.5 * (boxes_lo[idx, split_d] + boxes_hi[idx, split_d])
        lo1 = boxes_lo.copy()
        hi1 = boxes_hi.copy()
        hi1[idx, split_d] = m_val
        lo2 = boxes_lo.copy()
        hi2 = boxes_hi.copy()
        lo2[idx, split_d] = m_val
        boxes_lo = np.concatenate([lo1, lo2], axis=0)
        boxes_hi = np.concatenate([hi1, hi2], axis=0)

    # 3. Fine-level branch-and-bound for low-DOF chains (m <= 3) where individual fine pairs can be proven
    if m > 3:
        return np.zeros((A, B), dtype=bool)

    r_max_i = np.linalg.norm(ci, axis=1)
    r_max_j = np.linalg.norm(cj, axis=1)
    r_sum = ri[:, None] + rj[None, :]
    L_split = L_base + L_ri_coeff * float(r_max_i.max()) + L_rj_coeff * float(r_max_j.max())

    active_lo = lo[None, :].copy()
    active_hi = hi[None, :].copy()
    witness = np.zeros((A, B), dtype=bool)
    proven = np.zeros((A, B), dtype=bool)

    for _ in range(max_iters):
        if len(active_lo) == 0:
            proven[~witness] = True
            break
        mid = 0.5 * (active_lo + active_hi)
        h = 0.5 * (active_hi - active_lo)
        Ri, pi = _eval_joint_chain(kin, ch_i, mid, act_to_col)
        Rj, pj = _eval_joint_chain(kin, ch_j, mid, act_to_col)
        wi = pi[:, None, :] + np.einsum("nij,aj->nai", Ri, ci)
        wj = pj[:, None, :] + np.einsum("nij,bj->nbi", Rj, cj)
        d = np.linalg.norm(wi[:, :, None, :] - wj[:, None, :, :], axis=-1) - r_sum[None, :, :]
        witness |= (d <= 0.0).any(axis=0)
        slack = (
            (h @ L_base)[:, None, None]
            + (h @ L_ri_coeff)[:, None, None] * r_max_i[None, :, None]
            + (h @ L_rj_coeff)[:, None, None] * r_max_j[None, None, :]
            + 1e-5
        )
        undecided = (~witness)[None, :, :] & (d <= slack)
        box_keep = undecided.any(axis=(1, 2))
        if not np.any(box_keep):
            proven[~witness] = True
            break
        active_lo = active_lo[box_keep]
        active_hi = active_hi[box_keep]
        h = h[box_keep]
        if len(active_lo) * 2 > max_boxes:
            pair_undec = undecided.any(axis=0)
            proven |= (~witness) & (~pair_undec)
            break
        split_d = np.argmax(h * L_split[None, :], axis=1)
        idx = np.arange(len(active_lo))
        m_val = 0.5 * (active_lo[idx, split_d] + active_hi[idx, split_d])
        lo1 = active_lo.copy()
        hi1 = active_hi.copy()
        hi1[idx, split_d] = m_val
        lo2 = active_lo.copy()
        hi2 = active_hi.copy()
        lo2[idx, split_d] = m_val
        active_lo = np.concatenate([lo1, lo2], axis=0)
        active_hi = np.concatenate([hi1, hi2], axis=0)

    return proven


_ANALYSIS_CACHE: dict[str, dict[str, Any]] = {}


def generate_coarse_srdf(
    robot,
    robot_coll,
    fine_srdf_path: str | Path | None = None,
    out_path: str | Path | None = None,
    max_boxes: int = 2048,
) -> dict[str, Any]:
    """Derive a COARSE SRDF from the fine SRDF plus any link pairs provably unable to collide
    within joint limits via a conservative kinematic-chain reachability + Lipschitz bound.

    Returns a dict with:
      - ``coarse_srdf_xml``: XML string of the generated coarse SRDF
      - ``disabled_link_pairs``: set[frozenset[str]] of disabled link pairs in the coarse SRDF
      - ``provably_separated_fine``: dict[(li, lj), np.ndarray(bool)] per active fine link pair
      - ``stats``: dict of link-pair and fine-pair masking counts
    """
    rad_full = np.asarray(robot_coll.coll.radius, dtype=np.float64)
    loc_full = np.asarray(robot_coll.coll.pose.translation(), dtype=np.float64)
    act_i = np.asarray(robot_coll.active_idx_i, dtype=np.int32)
    act_j = np.asarray(robot_coll.active_idx_j, dtype=np.int32)

    h = hashlib.sha1()
    h.update(str(id(robot)).encode())
    h.update(rad_full.tobytes())
    h.update(loc_full.tobytes())
    h.update(act_i.tobytes())
    h.update(act_j.tobytes())
    h.update(f"{fine_srdf_path}:{max_boxes}".encode())
    key = h.hexdigest()

    if key not in _ANALYSIS_CACHE:
        kin = _extract_robot_kinematics(robot)
        link_names = kin["link_names"]
        fine_disabled = parse_srdf_disabled_pairs(fine_srdf_path) if fine_srdf_path else set()

        # Also infer disabled pairs from active_idx_i/j vs all link pairs
        active_set = {
            frozenset((link_names[int(i)], link_names[int(j)])) for i, j in zip(act_i, act_j)
        }
        n_links = len(link_names)
        all_disabled = set(fine_disabled)
        for i in range(n_links):
            for j in range(i + 1, n_links):
                p = frozenset((link_names[i], link_names[j]))
                if p not in active_set:
                    all_disabled.add(p)

        provably_separated_fine: dict[tuple[int, int], np.ndarray] = {}
        newly_masked_links: list[tuple[str, str]] = []
        tot_lp = 0
        masked_lp = 0
        tot_fp = 0
        masked_fp = 0

        for li, lj in zip(act_i, act_j):
            li, lj = int(li), int(lj)
            vi = rad_full[li] > 0.0
            vj = rad_full[lj] > 0.0
            if not vi.any() or not vj.any():
                continue
            tot_lp += 1
            ci, ri = loc_full[li][vi], rad_full[li][vi]
            cj, rj = loc_full[lj][vj], rad_full[lj][vj]
            tot_fp += len(ri) * len(rj)

            prov = _prove_link_pair_separated(kin, li, lj, ci, ri, cj, rj, max_boxes=max_boxes)
            provably_separated_fine[(li, lj)] = prov
            n_prov = int(prov.sum())
            masked_fp += n_prov
            if prov.all():
                masked_lp += 1
                pair_names = tuple(sorted((link_names[li], link_names[lj])))
                newly_masked_links.append(pair_names)
                all_disabled.add(frozenset(pair_names))

        # Build coarse SRDF XML
        lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<robot name="coarse_srdf">']
        for pair in sorted(tuple(sorted(p)) for p in all_disabled):
            reason = "ProvablyUnreachable" if pair in newly_masked_links else "FineSRDF"
            lines.append(
                f'  <disable_collisions link1="{pair[0]}" link2="{pair[1]}" reason="{reason}"/>'
            )
        lines.append("</robot>\n")
        xml_str = "\n".join(lines)

        _ANALYSIS_CACHE[key] = dict(
            coarse_srdf_xml=xml_str,
            disabled_link_pairs=all_disabled,
            newly_masked_links=newly_masked_links,
            provably_separated_fine=provably_separated_fine,
            stats=dict(
                total_active_link_pairs=tot_lp,
                masked_link_pairs=masked_lp,
                total_fine_pairs=tot_fp,
                masked_fine_pairs=masked_fp,
            ),
        )

    res = _ANALYSIS_CACHE[key]
    if out_path is not None:
        Path(out_path).write_text(res["coarse_srdf_xml"])
    return res
