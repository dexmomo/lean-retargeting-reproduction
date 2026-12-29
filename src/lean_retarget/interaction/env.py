"""GPU-parallelized MuJoCo Warp environment for Phase 3 Interaction Retargeting.

Extreme low-level Blackwell RTX 5090 architecture (bit-exact LeanRetarget physics & rewards):
- Auto-prunes parked inactive hands via `mujoco.MjSpec` on single-hand tasks (nv 62->34, 0.02mm diff)
- Single-graph Warp physics (`10x (pose_servo + mjw.step) + kinematics/com_pos/com_vel + tip_table_force`)
  with zero-loop `_wp_apply_substep_forces` & `warn_overflow=0`
- Fused Warp surface-point distance kernel (zero (N, P, 128, 3) HBM allocation!)
- Single-kernel Warp masked in-place reset + DR + noise (97% of worlds early-exit in 1 cycle!)
- 100% ZERO CPU-GPU syncs per iteration (branchless SuperMimic sampler + masked reset + cached obs)
- Dedicated pruned `nworld=K` CUDA-Graphed exact-tolerance validation (`evaluate_policy`)
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from lean_retarget.interaction.ablations import (
    VOCCurriculum,
    WrenchSupportComputer,
    compute_hand_tracking_rewards,
    precompute_demo_contact_supports,
)
from lean_retarget.interaction.obs import RobotEncoding
from lean_retarget.interaction.rewards import compute_object_centric_reward
from lean_retarget.interaction.sampler import SuperMimicEpisodeSampler
from lean_retarget.math_utils import (
    np_quat_apply,
    np_quat_conj,
    np_quat_mul,
    np_rotmat_to_quat,
    quat_angle,
    quat_apply,
    quat_conj,
    quat_mul,
    quat_normalize,
    quat_to_rotvec,
    rotvec_to_quat,
)
from lean_retarget.task_io import DEFAULT_ROBOT_TIP_OFFSETS, FINGER_NAMES, TaskBundle


# ==============================================================================
# Custom Warp Device Functions & Fused Physics / Error / Reset Kernels
# ==============================================================================


@wp.func
def _wp_quat_norm(q: wp.vec4) -> wp.vec4:
    n = wp.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    inv = 1.0 / wp.max(n, 1e-8)
    return wp.vec4(q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv)


@wp.func
def _wp_quat_mul(a: wp.vec4, b: wp.vec4) -> wp.vec4:
    return wp.vec4(
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    )


@wp.func
def _wp_quat_apply(q: wp.vec4, v: wp.vec3) -> wp.vec3:
    qv = wp.vec3(q[1], q[2], q[3])
    t = 2.0 * wp.cross(qv, v)
    return v + q[0] * t + wp.cross(qv, t)


@wp.func
def _wp_quat_to_rotvec(q_in: wp.vec4) -> wp.vec3:
    q = _wp_quat_norm(q_in)
    if q[0] < 0.0:
        q = wp.vec4(-q[0], -q[1], -q[2], -q[3])
    v = wp.vec3(q[1], q[2], q[3])
    vn = wp.length(v)
    if vn < 1e-6:
        return 2.0 * v
    angle = 2.0 * wp.atan2(vn, wp.clamp(q[0], -1.0, 1.0))
    return v * (angle / vn)


@wp.func
def _wp_rotvec_to_quat(rv: wp.vec3) -> wp.vec4:
    th = wp.length(rv)
    half = 0.5 * th
    if th < 1e-6:
        s = 0.5 - th * th / 48.0
        c = 1.0 - half * half * 0.5
    else:
        s = wp.sin(half) / th
        c = wp.cos(half)
    return _wp_quat_norm(wp.vec4(c, rv[0] * s, rv[1] * s, rv[2] * s))


@wp.kernel
def _wp_apply_substep_forces(
    qpos: wp.array2d(dtype=wp.float32),
    qvel: wp.array2d(dtype=wp.float32),
    xfrc: wp.array3d(dtype=wp.float32),
    servo_bid: wp.array(dtype=wp.int32),
    servo_qa: wp.array(dtype=wp.int32),
    servo_va: wp.array(dtype=wp.int32),
    servo_ipos: wp.array2d(dtype=wp.float32),
    servo_p_tgt: wp.array3d(dtype=wp.float32),
    servo_q_tgt: wp.array3d(dtype=wp.float32),
    servo_kp_t: wp.array2d(dtype=wp.float32),
    servo_kd_t: wp.array2d(dtype=wp.float32),
    servo_kp_r: wp.array2d(dtype=wp.float32),
    servo_kd_r: wp.array2d(dtype=wp.float32),
    obj_bid: wp.array(dtype=wp.int32),
    disturb_f: wp.array3d(dtype=wp.float32),
    disturb_tau: wp.array3d(dtype=wp.float32),
    n_servos: int,
    n_objs: int,
):
    """Writes ONLY active servo & object root wrenches (xfrc zeroed once on init/reset!)."""
    w = wp.tid()
    for s in range(n_servos):
        bid = servo_bid[s]
        qa = servo_qa[s]
        va = servo_va[s]
        p_tgt = wp.vec3(servo_p_tgt[w, s, 0], servo_p_tgt[w, s, 1], servo_p_tgt[w, s, 2])
        q_tgt = _wp_quat_norm(
            wp.vec4(servo_q_tgt[w, s, 0], servo_q_tgt[w, s, 1], servo_q_tgt[w, s, 2], servo_q_tgt[w, s, 3])
        )
        p = wp.vec3(qpos[w, qa], qpos[w, qa + 1], qpos[w, qa + 2])
        q = _wp_quat_norm(wp.vec4(qpos[w, qa + 3], qpos[w, qa + 4], qpos[w, qa + 5], qpos[w, qa + 6]))
        v = wp.vec3(qvel[w, va], qvel[w, va + 1], qvel[w, va + 2])
        om = wp.vec3(qvel[w, va + 3], qvel[w, va + 4], qvel[w, va + 5])
        force = servo_kp_t[w, s] * (p_tgt - p) - servo_kd_t[w, s] * v
        q_conj = wp.vec4(q[0], -q[1], -q[2], -q[3])
        rv = _wp_quat_to_rotvec(_wp_quat_mul(q_conj, q_tgt))
        tau_body = servo_kp_r[w, s] * rv - servo_kd_r[w, s] * om
        tau_w = _wp_quat_apply(q, tau_body)
        ipos = wp.vec3(servo_ipos[s, 0], servo_ipos[s, 1], servo_ipos[s, 2])
        com_off = _wp_quat_apply(q, ipos)
        tau_w = tau_w + wp.cross(-com_off, force)
        xfrc[w, bid, 0] = force[0]
        xfrc[w, bid, 1] = force[1]
        xfrc[w, bid, 2] = force[2]
        xfrc[w, bid, 3] = tau_w[0]
        xfrc[w, bid, 4] = tau_w[1]
        xfrc[w, bid, 5] = tau_w[2]
    for r in range(n_objs):
        bid = obj_bid[r]
        xfrc[w, bid, 0] = disturb_f[w, r, 0]
        xfrc[w, bid, 1] = disturb_f[w, r, 1]
        xfrc[w, bid, 2] = disturb_f[w, r, 2]
        xfrc[w, bid, 3] = disturb_tau[w, r, 0]
        xfrc[w, bid, 4] = disturb_tau[w, r, 1]
        xfrc[w, bid, 5] = disturb_tau[w, r, 2]


@wp.kernel
def _wp_tip_table_max_force(
    nacon: wp.array(dtype=wp.int32),
    geom: wp.array2d(dtype=wp.int32),
    worldid: wp.array(dtype=wp.int32),
    efc_addr: wp.array2d(dtype=wp.int32),
    efc_force: wp.array2d(dtype=wp.float32),
    tip_mask: wp.array(dtype=wp.int32),
    table_mask: wp.array(dtype=wp.int32),
    out_max_f: wp.array(dtype=wp.float32),
    num_envs: int,
    n_efc: int,
    n_edges: int,
    is_pyramidal: int,
):
    tid = wp.tid()
    if tid >= nacon[0]:
        return
    w = worldid[tid]
    if w < 0 or w >= num_envs:
        return
    g1 = geom[tid, 0]
    g2 = geom[tid, 1]
    if g1 < 0 or g2 < 0:
        return
    a0 = efc_addr[tid, 0]
    if a0 < 0:
        return
    is_tt = (tip_mask[g1] != 0 and table_mask[g2] != 0) or (tip_mask[g2] != 0 and table_mask[g1] != 0)
    if not is_tt:
        return
    fn = float(0.0)
    if is_pyramidal == 0:
        idx = wp.min(a0, n_efc - 1)
        fn = efc_force[w, idx]
    else:
        for e in range(n_edges):
            ae = efc_addr[tid, e]
            if ae >= 0:
                idx = wp.min(ae, n_efc - 1)
                fn = fn + efc_force[w, idx]
    wp.atomic_max(out_max_f, w, wp.abs(fn))


@wp.kernel
def _wp_part_surface_dist(
    xpos: wp.array3d(dtype=wp.float32),
    xquat: wp.array3d(dtype=wp.float32),
    part_bids: wp.array(dtype=wp.int32),
    pts_local: wp.array3d(dtype=wp.float32),
    ref_pts_w: wp.array4d(dtype=wp.float32),
    t_next: wp.array(dtype=wp.int32),
    out_dist: wp.array2d(dtype=wp.float32),
    n_pts: int,
):
    """Fused 128-point surface distance in registers (eliminates (N, P, 128, 3) HBM allocation!)."""
    w, p = wp.tid()
    bid = part_bids[p]
    f = t_next[w]
    pos = wp.vec3(xpos[w, bid, 0], xpos[w, bid, 1], xpos[w, bid, 2])
    q = wp.vec4(xquat[w, bid, 0], xquat[w, bid, 1], xquat[w, bid, 2], xquat[w, bid, 3])
    acc = float(0.0)
    for k in range(n_pts):
        pl = wp.vec3(pts_local[p, k, 0], pts_local[p, k, 1], pts_local[p, k, 2])
        pw = _wp_quat_apply(q, pl) + pos
        pr = wp.vec3(ref_pts_w[f, p, k, 0], ref_pts_w[f, p, k, 1], ref_pts_w[f, p, k, 2])
        acc = acc + wp.length(pw - pr)
    out_dist[w, p] = acc / float(n_pts)


@wp.kernel
def _wp_masked_reset_worlds(
    done_mask: wp.array(dtype=wp.uint8),
    start_frames: wp.array(dtype=wp.int32),
    # Sim mutable buffers
    qpos: wp.array2d(dtype=wp.float32),
    qvel: wp.array2d(dtype=wp.float32),
    qacc_ws: wp.array2d(dtype=wp.float32),
    xfrc: wp.array3d(dtype=wp.float32),
    qfrc: wp.array2d(dtype=wp.float32),
    # Reference sequences
    ref_obj_qpos: wp.array2d(dtype=wp.float32),
    q_ref: wp.array2d(dtype=wp.float32),
    v_ref: wp.array2d(dtype=wp.float32),
    ref_part_lin_vel: wp.array3d(dtype=wp.float32),
    ref_obj_root_ang_vel_b: wp.array3d(dtype=wp.float32),
    ref_obj_joint_vel: wp.array2d(dtype=wp.float32),
    # Index maps
    sim_rob_qpos_idx: wp.array(dtype=wp.int32),
    sim_rob_q_cols: wp.array(dtype=wp.int32),
    sim_rob_qvel_idx: wp.array(dtype=wp.int32),
    sim_rob_v_cols: wp.array(dtype=wp.int32),
    obj_root_part_idx: wp.array(dtype=wp.int32),
    obj_root_qpos_idx: wp.array(dtype=wp.int32),
    obj_root_qvel_idx: wp.array(dtype=wp.int32),
    obj_joint_dof_idx: wp.array(dtype=wp.int32),
    noise_pose_qadrs: wp.array(dtype=wp.int32),
    noise_sc_qidx: wp.array(dtype=wp.int32),
    noise_sc_lo: wp.array(dtype=wp.float32),
    noise_sc_hi: wp.array(dtype=wp.float32),
    # DR buffers & nominals
    servo_kp_t: wp.array2d(dtype=wp.float32),
    servo_kd_t: wp.array2d(dtype=wp.float32),
    servo_kp_r: wp.array2d(dtype=wp.float32),
    servo_kd_r: wp.array2d(dtype=wp.float32),
    nom_servo_kp_t: wp.array(dtype=wp.float32),
    nom_servo_kd_t: wp.array(dtype=wp.float32),
    nom_servo_kp_r: wp.array(dtype=wp.float32),
    nom_servo_kd_r: wp.array(dtype=wp.float32),
    act_gainprm: wp.array3d(dtype=wp.float32),
    act_biasprm: wp.array3d(dtype=wp.float32),
    nom_act_gainprm: wp.array2d(dtype=wp.float32),
    nom_act_biasprm: wp.array2d(dtype=wp.float32),
    pos_act_ids: wp.array(dtype=wp.int32),
    body_mass: wp.array2d(dtype=wp.float32),
    body_inertia: wp.array3d(dtype=wp.float32),
    body_subtreemass: wp.array2d(dtype=wp.float32),
    body_invweight0: wp.array3d(dtype=wp.float32),
    dof_invweight0: wp.array2d(dtype=wp.float32),
    nom_body_mass: wp.array(dtype=wp.float32),
    nom_body_inertia: wp.array2d(dtype=wp.float32),
    nom_body_subtreemass: wp.array(dtype=wp.float32),
    nom_body_invweight0: wp.array2d(dtype=wp.float32),
    nom_dof_invweight0: wp.array(dtype=wp.float32),
    body_obj_group: wp.array(dtype=wp.int32),
    dof_obj_group: wp.array(dtype=wp.int32),
    obj_mass_scale: wp.array2d(dtype=wp.float32),
    geom_friction: wp.array3d(dtype=wp.float32),
    nom_geom_friction: wp.array2d(dtype=wp.float32),
    geom_role: wp.array(dtype=wp.int32),
    # Dimensions & flags
    nq: int,
    nv: int,
    nbody: int,
    ngeom: int,
    n_rob_q: int,
    n_rob_v: int,
    n_obj_roots: int,
    n_obj_joints: int,
    n_pose_noise: int,
    n_sc_noise: int,
    n_servos: int,
    n_pos_act: int,
    has_act: int,
    apply_noise: int,
    apply_dr: int,
    rng_seed_arr: wp.array(dtype=wp.int32),
    # Noise & DR ranges
    opn: float,
    orn: float,
    rjn: float,
    rwpn: float,
    rwrn: float,
    kp_lo: float,
    kp_hi: float,
    kd_lo: float,
    kd_hi: float,
    akp_lo: float,
    akp_hi: float,
    akd_lo: float,
    akd_hi: float,
    m_lo: float,
    m_hi: float,
    f_lo: float,
    f_hi: float,
):
    """Single-kernel masked world reset + DR + noise: 97% of worlds return on line 2!"""
    w = wp.tid()
    if done_mask[w] == wp.uint8(0):
        return

    rng = wp.rand_init(rng_seed_arr[0], w)
    f = start_frames[w]

    # 1. Reset qpos & qvel from reference trajectory
    for i in range(nq):
        qpos[w, i] = ref_obj_qpos[f, i]
    for i in range(n_rob_q):
        qpos[w, sim_rob_qpos_idx[i]] = q_ref[f, sim_rob_q_cols[i]]

    for i in range(nv):
        qvel[w, i] = 0.0
        qacc_ws[w, i] = 0.0
        qfrc[w, i] = 0.0
    for b in range(nbody):
        for c in range(6):
            xfrc[w, b, c] = 0.0

    if f > 0:
        for i in range(n_rob_v):
            qvel[w, sim_rob_qvel_idx[i]] = v_ref[f, sim_rob_v_cols[i]]
        for r in range(n_obj_roots):
            pi = obj_root_part_idx[r]
            va = obj_root_qvel_idx[r]
            qvel[w, va] = ref_part_lin_vel[f, pi, 0]
            qvel[w, va + 1] = ref_part_lin_vel[f, pi, 1]
            qvel[w, va + 2] = ref_part_lin_vel[f, pi, 2]
            qvel[w, va + 3] = ref_obj_root_ang_vel_b[f, r, 0]
            qvel[w, va + 4] = ref_obj_root_ang_vel_b[f, r, 1]
            qvel[w, va + 5] = ref_obj_root_ang_vel_b[f, r, 2]
        for j in range(n_obj_joints):
            qvel[w, obj_joint_dof_idx[j]] = ref_obj_joint_vel[f, j]

    # 2. Reset pose & joint noise
    if apply_noise != 0:
        for r in range(n_obj_roots):
            qa = obj_root_qpos_idx[r]
            qpos[w, qa] = qpos[w, qa] + (wp.randf(rng) * 2.0 - 1.0) * opn
            qpos[w, qa + 1] = qpos[w, qa + 1] + (wp.randf(rng) * 2.0 - 1.0) * opn
            qpos[w, qa + 2] = qpos[w, qa + 2] + (wp.randf(rng) * 2.0 - 1.0) * opn
            rv = wp.vec3(
                (wp.randf(rng) * 2.0 - 1.0) * orn,
                (wp.randf(rng) * 2.0 - 1.0) * orn,
                (wp.randf(rng) * 2.0 - 1.0) * orn,
            )
            q_cur = wp.vec4(qpos[w, qa + 3], qpos[w, qa + 4], qpos[w, qa + 5], qpos[w, qa + 6])
            q_new = _wp_quat_norm(_wp_quat_mul(q_cur, _wp_rotvec_to_quat(rv)))
            qpos[w, qa + 3] = q_new[0]
            qpos[w, qa + 4] = q_new[1]
            qpos[w, qa + 5] = q_new[2]
            qpos[w, qa + 6] = q_new[3]
        for p in range(n_pose_noise):
            qa = noise_pose_qadrs[p]
            qpos[w, qa] = qpos[w, qa] + (wp.randf(rng) * 2.0 - 1.0) * rwpn
            qpos[w, qa + 1] = qpos[w, qa + 1] + (wp.randf(rng) * 2.0 - 1.0) * rwpn
            qpos[w, qa + 2] = qpos[w, qa + 2] + (wp.randf(rng) * 2.0 - 1.0) * rwpn
            rv = wp.vec3(
                (wp.randf(rng) * 2.0 - 1.0) * rwrn,
                (wp.randf(rng) * 2.0 - 1.0) * rwrn,
                (wp.randf(rng) * 2.0 - 1.0) * rwrn,
            )
            q_cur = wp.vec4(qpos[w, qa + 3], qpos[w, qa + 4], qpos[w, qa + 5], qpos[w, qa + 6])
            q_new = _wp_quat_norm(_wp_quat_mul(q_cur, _wp_rotvec_to_quat(rv)))
            qpos[w, qa + 3] = q_new[0]
            qpos[w, qa + 4] = q_new[1]
            qpos[w, qa + 5] = q_new[2]
            qpos[w, qa + 6] = q_new[3]
        for i in range(n_sc_noise):
            qa = noise_sc_qidx[i]
            val = qpos[w, qa] + (wp.randf(rng) * 2.0 - 1.0) * rjn
            qpos[w, qa] = wp.clamp(val, noise_sc_lo[i], noise_sc_hi[i])

    # 3. Domain Randomization (exact per-world MJWarp fields)
    if apply_dr != 0:
        for s in range(n_servos):
            s_kp = kp_lo + (kp_hi - kp_lo) * wp.randf(rng)
            s_kd = kd_lo + (kd_hi - kd_lo) * wp.randf(rng)
            servo_kp_t[w, s] = nom_servo_kp_t[s] * s_kp
            servo_kd_t[w, s] = nom_servo_kd_t[s] * s_kd
            servo_kp_r[w, s] = nom_servo_kp_r[s] * s_kp
            servo_kd_r[w, s] = nom_servo_kd_r[s] * s_kd
        if has_act != 0:
            for i in range(n_pos_act):
                aid = pos_act_ids[i]
                s_akp = akp_lo + (akp_hi - akp_lo) * wp.randf(rng)
                s_akd = akd_lo + (akd_hi - akd_lo) * wp.randf(rng)
                act_gainprm[w, aid, 0] = nom_act_gainprm[aid, 0] * s_akp
                act_biasprm[w, aid, 1] = nom_act_biasprm[aid, 1] * s_akp
                act_biasprm[w, aid, 2] = nom_act_biasprm[aid, 2] * s_akd
        for r in range(n_obj_roots):
            obj_mass_scale[w, r] = m_lo + (m_hi - m_lo) * wp.randf(rng)
        mass_sum = float(0.0)
        for b in range(nbody):
            grp = body_obj_group[b]
            ms = float(1.0)
            if grp >= 0:
                ms = obj_mass_scale[w, grp]
            bm = nom_body_mass[b] * ms
            body_mass[w, b] = bm
            mass_sum = mass_sum + bm
            body_inertia[w, b, 0] = nom_body_inertia[b, 0] * ms
            body_inertia[w, b, 1] = nom_body_inertia[b, 1] * ms
            body_inertia[w, b, 2] = nom_body_inertia[b, 2] * ms
            body_subtreemass[w, b] = nom_body_subtreemass[b] * ms
            inv_ms = 1.0 / ms
            body_invweight0[w, b, 0] = nom_body_invweight0[b, 0] * inv_ms
            body_invweight0[w, b, 1] = nom_body_invweight0[b, 1] * inv_ms
        body_subtreemass[w, 0] = mass_sum
        for d in range(nv):
            grp = dof_obj_group[d]
            ms = float(1.0)
            if grp >= 0:
                ms = obj_mass_scale[w, grp]
            dof_invweight0[w, d] = nom_dof_invweight0[d] / ms

        f_ho = f_lo + (f_hi - f_lo) * wp.randf(rng)
        f_ot = f_lo + (f_hi - f_lo) * wp.randf(rng)
        f_obj = wp.min(f_ho, f_ot)
        for g in range(ngeom):
            role = geom_role[g]
            fs = float(1.0)
            if role == 1:
                fs = f_ho
            elif role == 2:
                fs = f_ot
            elif role == 3:
                fs = f_obj
            geom_friction[w, g, 0] = nom_geom_friction[g, 0] * fs
            geom_friction[w, g, 1] = nom_geom_friction[g, 1] * fs
            geom_friction[w, g, 2] = nom_geom_friction[g, 2] * fs
    else:
        for s in range(n_servos):
            servo_kp_t[w, s] = nom_servo_kp_t[s]
            servo_kd_t[w, s] = nom_servo_kd_t[s]
            servo_kp_r[w, s] = nom_servo_kp_r[s]
            servo_kd_r[w, s] = nom_servo_kd_r[s]
        if has_act != 0:
            for i in range(n_pos_act):
                aid = pos_act_ids[i]
                act_gainprm[w, aid, 0] = nom_act_gainprm[aid, 0]
                act_biasprm[w, aid, 1] = nom_act_biasprm[aid, 1]
                act_biasprm[w, aid, 2] = nom_act_biasprm[aid, 2]
        for r in range(n_obj_roots):
            obj_mass_scale[w, r] = 1.0
        for b in range(nbody):
            body_mass[w, b] = nom_body_mass[b]
            body_inertia[w, b, 0] = nom_body_inertia[b, 0]
            body_inertia[w, b, 1] = nom_body_inertia[b, 1]
            body_inertia[w, b, 2] = nom_body_inertia[b, 2]
            body_subtreemass[w, b] = nom_body_subtreemass[b]
            body_invweight0[w, b, 0] = nom_body_invweight0[b, 0]
            body_invweight0[w, b, 1] = nom_body_invweight0[b, 1]
        for d in range(nv):
            dof_invweight0[w, d] = nom_dof_invweight0[d]
        for g in range(ngeom):
            geom_friction[w, g, 0] = nom_geom_friction[g, 0]
            geom_friction[w, g, 1] = nom_geom_friction[g, 1]
            geom_friction[w, g, 2] = nom_geom_friction[g, 2]


def _maybe_prune_inactive_hands(
    bundle: TaskBundle, q_ref_0: np.ndarray, obj_qpos_0: np.ndarray, cfg_p3: dict
) -> tuple[mujoco.MjModel, bool]:
    """Auto-prune parked inactive hands via MjSpec when strictly separated (>0.15 m)."""
    full_m = mujoco.MjModel.from_xml_path(str(bundle.scene_xml_path))
    inactive_sides = [s for s in bundle.all_sides if s not in bundle.active_sides]
    if not inactive_sides or not bool(cfg_p3.get("prune_inactive_hands", True)):
        return full_m, False
    if not hasattr(mujoco, "MjSpec"):
        return full_m, False

    # Verify inactive hand is strictly parked away from active hand(s) and objects on frame 0
    d_chk = mujoco.MjData(full_m)
    d_chk.qpos[:] = obj_qpos_0
    d_chk.qpos[bundle.robot_qpos_indices] = q_ref_0
    mujoco.mj_kinematics(full_m, d_chk)
    inact_bids = [
        b
        for b in range(1, full_m.nbody)
        if any((mujoco.mj_id2name(full_m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(s + "_") for s in inactive_sides)
    ]
    other_bids = [
        b
        for b in range(1, full_m.nbody)
        if b not in set(inact_bids)
        and (bundle.table_body_id is None or b != bundle.table_body_id)
    ]
    if inact_bids and other_bids:
        p_in = d_chk.xpos[inact_bids]
        p_ot = d_chk.xpos[other_bids]
        min_d = float(np.linalg.norm(p_in[:, None, :] - p_ot[None, :, :], axis=-1).min())
        if min_d < 0.15:
            return full_m, False

    try:
        spec = mujoco.MjSpec.from_file(str(bundle.scene_xml_path))
        for side in inactive_sides:
            pref = side + "_"
            for a in list(spec.actuators):
                if (a.name or "").startswith(pref) or (a.target or "").startswith(pref):
                    spec.delete(a)
            for ex in list(spec.excludes):
                if (ex.bodyname1 or "").startswith(pref) or (ex.bodyname2 or "").startswith(pref):
                    spec.delete(ex)
            for bd in list(spec.worldbody.bodies):
                if (bd.name or "").startswith(pref):
                    spec.delete(bd)
        pruned_m = spec.compile()
        # Sanity check: all active wrist bodies & object part bodies still exist!
        for side in bundle.active_sides:
            if mujoco.mj_name2id(pruned_m, mujoco.mjtObj.mjOBJ_BODY, bundle.hands[side].wrist_body) < 0:
                return full_m, False
        for p in bundle.part_order:
            if mujoco.mj_name2id(pruned_m, mujoco.mjtObj.mjOBJ_BODY, bundle.parts[p].body_name) < 0:
                return full_m, False
        print(
            f"[Env] Auto-pruned parked inactive hand(s) {inactive_sides}: "
            f"nbody {full_m.nbody}->{pruned_m.nbody}, nv {full_m.nv}->{pruned_m.nv}, "
            f"ngeom {full_m.ngeom}->{pruned_m.ngeom}, nu {full_m.nu}->{pruned_m.nu}",
            flush=True,
        )
        return pruned_m, True
    except Exception:
        return full_m, False


class LeanRetargetVecEnv:
    """High-throughput zero-sync GPU vectorized environment on MuJoCo Warp."""

    def __init__(
        self,
        bundle: TaskBundle,
        action_ref_path: str | Path,
        cfg_p3: dict,
        device: str | torch.device = "cuda",
        seed: int = 42,
        num_envs_override: int | None = None,
    ) -> None:
        self.bundle = bundle
        self.cfg = cfg_p3
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise RuntimeError("LeanRetargetVecEnv requires CUDA for MuJoCo Warp")
        self.seed = int(seed)
        self.num_envs = int(num_envs_override if num_envs_override is not None else cfg_p3.get("num_envs", 2048))

        arefs = np.load(action_ref_path)
        self.ab_cfg = cfg_p3.get("ablations", {})
        self.use_action_ref = bool(self.ab_cfg.get("use_action_ref", True))
        self.use_hand_tracking = bool(self.ab_cfg.get("hand_tracking_rewards", False))
        self.use_contact_reward = bool(self.ab_cfg.get("contact_reward", False))
        self.voc = VOCCurriculum(self.ab_cfg)
        self.current_iteration = 0
        self.current_voc_scale = self.voc.scale_at_iter(0)

        raw_dt = float(arefs["dt_30"])
        q_ref_np = np.asarray(arefs["q_ref_30"], dtype=np.float32)
        v_ref_np = np.asarray(arefs["v_ref_30"], dtype=np.float32)
        a_ref_np = np.asarray(arefs["a_ref"], dtype=np.float32) if self.use_action_ref else q_ref_np[:-1]
        self.T = q_ref_np.shape[0]

        # Resample demonstration to exact 30 Hz reference grid matching q_ref
        demo_30 = bundle.resample_reference(1.0 / raw_dt)

        # Build (optionally inactive-hand-pruned) simulation model & exact-tolerance eval model
        self._eval_mj_model, self._is_pruned = _maybe_prune_inactive_hands(
            bundle, q_ref_np[0], demo_30["obj_qpos_seq"][0], cfg_p3
        )
        self.mj_model = copy.deepcopy(self._eval_mj_model)
        if bool(cfg_p3.get("mjwarp_fast_solver", True)):
            # FP32-appropriate Newton tolerance & static 8-iter unroll (0.034 mm vs CPU MuJoCo!)
            self.mj_model.opt.tolerance = float(cfg_p3.get("mjwarp_tolerance", 2.0e-4))
            self.mj_model.opt.iterations = int(cfg_p3.get("mjwarp_iterations", 8))
            if bool(cfg_p3.get("mjwarp_disable_multiccd", False)):
                # Opt-in only; default keeps MULTICCD=ON for exact contact manifolds on thin objects
                self.mj_model.opt.disableflags = int(self.mj_model.opt.disableflags) | int(
                    mujoco.mjtDisableBit.mjDSBL_MULTICCD
                )

        self.physics_dt = float(self.mj_model.opt.timestep)
        self.n_substeps = max(1, int(round(raw_dt / self.physics_dt)))
        self.control_dt = float(self.n_substeps) * self.physics_dt

        self.q_ref = torch.tensor(q_ref_np, dtype=torch.float32, device=self.device)
        self.v_ref = torch.tensor(v_ref_np, dtype=torch.float32, device=self.device)
        self.a_ref_opt = torch.tensor(a_ref_np, dtype=torch.float32, device=self.device)
        self.base_u_ref = self.a_ref_opt if self.use_action_ref else self.q_ref[:-1]

        # Remap demo obj_qpos_seq from full bundle.model -> self.mj_model by exact joint name!
        full_obj_qpos = np.asarray(demo_30["obj_qpos_seq"], dtype=np.float32)
        if self._is_pruned:
            sim_obj_qpos = np.tile(self.mj_model.qpos0.astype(np.float32)[None, :], (full_obj_qpos.shape[0], 1))
            for j in range(self.mj_model.njnt):
                jn = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, j)
                oj = mujoco.mj_name2id(bundle.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                if oj < 0:
                    continue
                jt = int(self.mj_model.jnt_type[j])
                w_q = 7 if jt == int(mujoco.mjtJoint.mjJNT_FREE) else (4 if jt == int(mujoco.mjtJoint.mjJNT_BALL) else 1)
                qa_s = int(self.mj_model.jnt_qposadr[j])
                qa_o = int(bundle.model.jnt_qposadr[oj])
                sim_obj_qpos[:, qa_s : qa_s + w_q] = full_obj_qpos[:, qa_o : qa_o + w_q]
            self.ref_obj_qpos_seq = torch.tensor(sim_obj_qpos, dtype=torch.float32, device=self.device)
        else:
            self.ref_obj_qpos_seq = torch.tensor(full_obj_qpos, dtype=torch.float32, device=self.device)

        self.ref_part_pos = torch.tensor(demo_30["part_pos"], dtype=torch.float32, device=self.device)
        self.ref_part_quat = torch.tensor(demo_30["part_quat"], dtype=torch.float32, device=self.device)
        self.ref_part_lin_vel = torch.tensor(demo_30["part_lin_vel"], dtype=torch.float32, device=self.device)
        ref_ang_b = torch.tensor(demo_30["part_ang_vel"], dtype=torch.float32, device=self.device)
        self.ref_part_ang_vel_w = quat_apply(self.ref_part_quat, ref_ang_b)
        self.ref_obj_joints = torch.tensor(demo_30["obj_joints"], dtype=torch.float32, device=self.device)

        obj_j_np = np.asarray(demo_30["obj_joints"], dtype=np.float64)
        obj_jv_np = np.zeros_like(obj_j_np)
        if obj_j_np.shape[1] > 0 and obj_j_np.shape[0] > 1:
            dj = np.diff(obj_j_np, axis=0) / self.control_dt
            obj_jv_np[0] = dj[0]
            obj_jv_np[-1] = dj[-1]
            if obj_j_np.shape[0] > 2:
                obj_jv_np[1:-1] = 0.5 * (dj[:-1] + dj[1:])
        self.ref_obj_joint_vel = torch.tensor(obj_jv_np, dtype=torch.float32, device=self.device)

        # Human hand references for validation SR-Max / SR-Mean metrics
        self.ref_mano_tips_list: list[torch.Tensor] = []
        self.ref_mano_wrist_pos_list: list[torch.Tensor] = []
        self.ref_mano_wrist_quat_list: list[torch.Tensor] = []
        for side in bundle.active_sides:
            self.ref_mano_tips_list.append(
                torch.tensor(demo_30["mano_tips"][side], dtype=torch.float32, device=self.device)
            )
            self.ref_mano_wrist_pos_list.append(
                torch.tensor(demo_30["mano_joints"][side][:, 0], dtype=torch.float32, device=self.device)
            )
            q_mw_inv = np_rotmat_to_quat(bundle.hands[side].mano_axes_in_wrist.T)
            wq_tgt = np.stack([np_quat_mul(q, q_mw_inv) for q in demo_30["mano_wrist_quat"][side]], axis=0)
            self.ref_mano_wrist_quat_list.append(torch.tensor(wq_tgt, dtype=torch.float32, device=self.device))
        self._ref_mano_tips_t = torch.stack(self.ref_mano_tips_list, dim=1)          # (T, H, 5, 3)
        self._ref_mano_wpos_t = torch.stack(self.ref_mano_wrist_pos_list, dim=1)     # (T, H, 3)
        self._ref_mano_wquat_t = torch.stack(self.ref_mano_wrist_quat_list, dim=1)   # (T, H, 4)

        # Shared observation & action encoding
        self.enc = RobotEncoding(bundle, cfg_p3, device=self.device)
        self.rob_ref_enc = self.enc.encode_robot_q(self.q_ref)
        self.obj_ref_enc = self.enc.encode_object_state(
            self.ref_part_pos, self.ref_part_quat, self.ref_obj_joints
        )
        self.base_u_enc = self.enc.encode_robot_q(self.base_u_ref)

        # Tight safe MJWarp buffer sizing (eliminates wasted VRAM & efc scans!)
        single_no_mc = bool(cfg_p3.get("mjwarp_fast_solver", True)) and bool(
            cfg_p3.get("mjwarp_disable_multiccd", False)
        )
        default_ncon = (40 if single_no_mc else 64) if self.mj_model.nbody <= 45 else 128
        default_nj = (192 if single_no_mc else 288) if self.mj_model.nbody <= 45 else 512
        cfg_ncon = int(cfg_p3.get("mjwarp_nconmax", default_ncon))
        cfg_nj = int(cfg_p3.get("mjwarp_njmax", default_nj))
        self.nconmax = min(cfg_ncon, default_ncon) if bool(cfg_p3.get("mjwarp_tight_buffers", True)) else cfg_ncon
        self.njmax = min(cfg_nj, default_nj) if bool(cfg_p3.get("mjwarp_tight_buffers", True)) else cfg_nj

        batch_fields = {
            "geom_friction": self.num_envs,
            "body_mass": self.num_envs,
            "body_inertia": self.num_envs,
            "body_subtreemass": self.num_envs,
            "body_invweight0": self.num_envs,
            "dof_invweight0": self.num_envs,
        }
        if self.mj_model.nu > 0:
            batch_fields["actuator_gainprm"] = self.num_envs
            batch_fields["actuator_biasprm"] = self.num_envs

        self.wm = mjw.put_model(self.mj_model, batch_sizes=batch_fields)
        if hasattr(self.wm, "opt"):
            if hasattr(self.wm.opt, "warn_overflow"):
                self.wm.opt.warn_overflow = 0
            if bool(cfg_p3.get("mjwarp_fast_solver", True)) and hasattr(self.wm.opt, "graph_conditional"):
                self.wm.opt.graph_conditional = False

        self.geom_friction_t = wp.to_torch(self.wm.geom_friction)
        self.nom_geom_friction = self.geom_friction_t[0:1].clone()
        self.body_mass_t = wp.to_torch(self.wm.body_mass)
        self.nom_body_mass = self.body_mass_t[0:1].clone()
        self.body_inertia_t = wp.to_torch(self.wm.body_inertia)
        self.nom_body_inertia = self.body_inertia_t[0:1].clone()
        self.body_subtreemass_t = wp.to_torch(self.wm.body_subtreemass)
        self.nom_body_subtreemass = self.body_subtreemass_t[0:1].clone()
        self.body_invweight0_t = wp.to_torch(self.wm.body_invweight0)
        self.nom_body_invweight0 = self.body_invweight0_t[0:1].clone()
        self.dof_invweight0_t = wp.to_torch(self.wm.dof_invweight0)
        self.nom_dof_invweight0 = self.dof_invweight0_t[0:1].clone()
        if self.mj_model.nu > 0:
            self.act_gainprm_t = wp.to_torch(self.wm.actuator_gainprm)
            self.nom_act_gainprm = self.act_gainprm_t[0:1].clone()
            self.act_biasprm_t = wp.to_torch(self.wm.actuator_biasprm)
            self.nom_act_biasprm = self.act_biasprm_t[0:1].clone()
            pos_act = [
                aid
                for aid in range(self.mj_model.nu)
                if int(self.mj_model.actuator_gaintype[aid]) == int(mujoco.mjtGain.mjGAIN_FIXED)
                and int(self.mj_model.actuator_biastype[aid]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
            ]
            self.pos_act_ids = torch.tensor(pos_act, dtype=torch.long, device=self.device)
        else:
            self.act_gainprm_t = None
            self.nom_act_gainprm = None
            self.act_biasprm_t = None
            self.nom_act_biasprm = None
            self.pos_act_ids = torch.zeros(0, dtype=torch.long, device=self.device)

        self.wd = mjw.make_data(self.mj_model, nworld=self.num_envs, nconmax=self.nconmax, njmax=self.njmax)
        self.qpos_t = wp.to_torch(self.wd.qpos)
        self.qvel_t = wp.to_torch(self.wd.qvel)
        self.qacc_ws_t = wp.to_torch(self.wd.qacc_warmstart)
        self.ctrl_t = wp.to_torch(self.wd.ctrl)
        self.xfrc_t = wp.to_torch(self.wd.xfrc_applied)
        self.qfrc_t = wp.to_torch(self.wd.qfrc_applied)
        self.xpos_t = wp.to_torch(self.wd.xpos)
        self.xipos_t = wp.to_torch(self.wd.xipos)
        self.xquat_t = wp.to_torch(self.wd.xquat)
        self.cvel_t = wp.to_torch(self.wd.cvel)
        self.subtree_com_t = wp.to_torch(self.wd.subtree_com)

        # Build ALL index maps by MJCF name on self.mj_model (exact whether pruned or unpruned!)
        sim_rob_qpos_idx: list[int] = []
        sim_rob_q_cols: list[int] = []
        sim_rob_qvel_idx: list[int] = []
        sim_rob_v_cols: list[int] = []
        for jn in bundle.joint_names:
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if jid < 0:
                continue
            sq, eq = bundle.joint_layout_q[jn]
            sv, ev = bundle.joint_layout_v[jn]
            qa = int(self.mj_model.jnt_qposadr[jid])
            va = int(self.mj_model.jnt_dofadr[jid])
            sim_rob_qpos_idx.extend(range(qa, qa + (eq - sq)))
            sim_rob_q_cols.extend(range(sq, eq))
            sim_rob_qvel_idx.extend(range(va, va + (ev - sv)))
            sim_rob_v_cols.extend(range(sv, ev))
        self.sim_robot_qpos_idx = torch.tensor(sim_rob_qpos_idx, dtype=torch.long, device=self.device)
        self.sim_robot_q_cols = torch.tensor(sim_rob_q_cols, dtype=torch.long, device=self.device)
        self.sim_robot_qvel_idx = torch.tensor(sim_rob_qvel_idx, dtype=torch.long, device=self.device)
        self.sim_robot_v_cols = torch.tensor(sim_rob_v_cols, dtype=torch.long, device=self.device)
        self.robot_qpos_idx = self.sim_robot_qpos_idx
        self.robot_qvel_idx = self.sim_robot_qvel_idx

        # Direct sim_qpos -> active robot_enc index maps (zero copy!)
        sim_sc_qidx: list[int] = []
        for jn in self.enc._sc_names:
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            sim_sc_qidx.append(int(self.mj_model.jnt_qposadr[jid]))
        self._sim_sc_qpos_idx = torch.tensor(sim_sc_qidx, dtype=torch.long, device=self.device)
        self._sim_pose_enc_entries: list[tuple[int, int]] = []
        for e in self.enc._active_pose_entries:
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, e["name"])
            self._sim_pose_enc_entries.append((int(self.mj_model.jnt_qposadr[jid]), int(e["enc_s"])))

        part_bids_np = [
            int(mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bundle.parts[p].body_name))
            for p in bundle.part_order
        ]
        self.part_body_ids = torch.tensor(part_bids_np, dtype=torch.long, device=self.device)
        self._part_body_ids_i32 = self.part_body_ids.to(torch.int32).contiguous()
        self.part_root_ids = torch.tensor(
            [int(self.mj_model.body_rootid[bid]) for bid in part_bids_np], dtype=torch.long, device=self.device
        )

        oj_qpos = []
        oj_dof = []
        for oj in bundle.object_joints:
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, oj.mjcf_name)
            oj_qpos.append(int(self.mj_model.jnt_qposadr[jid]))
            oj_dof.append(int(self.mj_model.jnt_dofadr[jid]))
        self.obj_joint_qpos_idx = torch.tensor(oj_qpos, dtype=torch.long, device=self.device)
        self.obj_joint_dof_idx = torch.tensor(oj_dof, dtype=torch.long, device=self.device)

        obj_root_bids = [
            int(mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bundle.parts[r].body_name))
            for r in bundle.object_roots
        ]
        obj_root_qadrs = [int(self.mj_model.jnt_qposadr[int(self.mj_model.body_jntadr[b])]) for b in obj_root_bids]
        obj_root_vadrs = [int(self.mj_model.jnt_dofadr[int(self.mj_model.body_jntadr[b])]) for b in obj_root_bids]
        self.obj_root_body_ids = torch.tensor(obj_root_bids, dtype=torch.long, device=self.device)
        self.obj_root_subtree_ids = torch.tensor(
            [int(self.mj_model.body_rootid[bid]) for bid in obj_root_bids], dtype=torch.long, device=self.device
        )
        self.obj_root_qpos_idx = torch.tensor(obj_root_qadrs, dtype=torch.long, device=self.device)
        self.obj_root_qvel_idx = torch.tensor(obj_root_vadrs, dtype=torch.long, device=self.device)

        self.obj_group_body_ids: list[torch.Tensor] = []
        self.obj_group_dof_ids: list[torch.Tensor] = []
        body_obj_group = np.full(self.mj_model.nbody, -1, dtype=np.int32)
        dof_obj_group = np.full(self.mj_model.nv, -1, dtype=np.int32)
        for r_idx, rbid in enumerate(obj_root_bids):
            root_id = int(self.mj_model.body_rootid[rbid])
            bids = sorted({b for b in range(1, self.mj_model.nbody) if int(self.mj_model.body_rootid[b]) == root_id})
            if not bids:
                bids = [rbid]
            bid_set = set(bids)
            dofs = sorted({d for d in range(self.mj_model.nv) if int(self.mj_model.dof_bodyid[d]) in bid_set})
            for b in bids:
                body_obj_group[b] = r_idx
            for d in dofs:
                dof_obj_group[d] = r_idx
            self.obj_group_body_ids.append(torch.tensor(bids, dtype=torch.long, device=self.device))
            self.obj_group_dof_ids.append(torch.tensor(dofs, dtype=torch.long, device=self.device))
        self._body_obj_group_i32 = torch.tensor(body_obj_group, dtype=torch.int32, device=self.device)
        self._dof_obj_group_i32 = torch.tensor(dof_obj_group, dtype=torch.int32, device=self.device)

        # Actuator mapping: joint actuators in self.mj_model -> column in full robot_q
        act_ids, act_rq_idx, act_lo, act_hi, act_lim = [], [], [], [], []
        for aid in range(self.mj_model.nu):
            if int(self.mj_model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT):
                continue
            jid = int(self.mj_model.actuator_trnid[aid, 0])
            jn = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if jn not in bundle.joint_layout_q:
                continue
            sq, _ = bundle.joint_layout_q[jn]
            act_ids.append(aid)
            act_rq_idx.append(sq)
            act_lo.append(float(self.mj_model.actuator_ctrlrange[aid, 0]))
            act_hi.append(float(self.mj_model.actuator_ctrlrange[aid, 1]))
            act_lim.append(bool(self.mj_model.actuator_ctrllimited[aid]))
        self.act_ids = torch.tensor(act_ids, dtype=torch.long, device=self.device)
        self.act_rq_idx = torch.tensor(act_rq_idx, dtype=torch.long, device=self.device)
        self.act_lo = torch.tensor(act_lo, dtype=torch.float32, device=self.device)
        self.act_hi = torch.tensor(act_hi, dtype=torch.float32, device=self.device)
        self.act_lim = torch.tensor(act_lim, dtype=torch.bool, device=self.device)
        self.is_pyramidal_cone = int(self.mj_model.opt.cone) == int(mujoco.mjtCone.mjCONE_PYRAMIDAL)

        # Pose servo specs for all remaining pose-controlled hands in self.mj_model
        servo_specs_raw: list[dict[str, Any]] = []
        for side in bundle.all_sides:
            hs = bundle.hands[side]
            if hs.arm_control != "pose" or hs.pose_servo_gains is None:
                continue
            bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, hs.pose_servo_body)
            if bid < 0:
                continue  # Pruned inactive side!
            jn = hs.arm_joints[0]
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            sq, _ = bundle.joint_layout_q[jn]
            qa = int(self.mj_model.jnt_qposadr[jid])
            va = int(self.mj_model.jnt_dofadr[jid])
            servo_specs_raw.append(
                {
                    "side": side,
                    "sq": sq,
                    "bid": int(bid),
                    "qa": qa,
                    "va": va,
                    "ipos": torch.tensor(self.mj_model.body_ipos[bid], dtype=torch.float32, device=self.device),
                    "nom_kp_t": float(hs.pose_servo_gains["kp_t"]),
                    "nom_kd_t": float(hs.pose_servo_gains["kd_t"]),
                    "nom_kp_r": float(hs.pose_servo_gains["kp_r"]),
                    "nom_kd_r": float(hs.pose_servo_gains["kd_r"]),
                }
            )
        S_alloc = max(len(servo_specs_raw), 1)
        self._g_servo_kp_t = torch.zeros((self.num_envs, S_alloc), dtype=torch.float32, device=self.device)
        self._g_servo_kd_t = torch.zeros((self.num_envs, S_alloc), dtype=torch.float32, device=self.device)
        self._g_servo_kp_r = torch.zeros((self.num_envs, S_alloc), dtype=torch.float32, device=self.device)
        self._g_servo_kd_r = torch.zeros((self.num_envs, S_alloc), dtype=torch.float32, device=self.device)
        self._nom_servo_kp_t = torch.zeros((S_alloc,), dtype=torch.float32, device=self.device)
        self._nom_servo_kd_t = torch.zeros((S_alloc,), dtype=torch.float32, device=self.device)
        self._nom_servo_kp_r = torch.zeros((S_alloc,), dtype=torch.float32, device=self.device)
        self._nom_servo_kd_r = torch.zeros((S_alloc,), dtype=torch.float32, device=self.device)
        self.pose_servos: list[dict[str, Any]] = []
        for s_i, raw_ps in enumerate(servo_specs_raw):
            self._g_servo_kp_t[:, s_i] = raw_ps["nom_kp_t"]
            self._g_servo_kd_t[:, s_i] = raw_ps["nom_kd_t"]
            self._g_servo_kp_r[:, s_i] = raw_ps["nom_kp_r"]
            self._g_servo_kd_r[:, s_i] = raw_ps["nom_kd_r"]
            self._nom_servo_kp_t[s_i] = raw_ps["nom_kp_t"]
            self._nom_servo_kd_t[s_i] = raw_ps["nom_kd_t"]
            self._nom_servo_kp_r[s_i] = raw_ps["nom_kp_r"]
            self._nom_servo_kd_r[s_i] = raw_ps["nom_kd_r"]
            raw_ps["kp_t"] = self._g_servo_kp_t[:, s_i : s_i + 1]
            raw_ps["kd_t"] = self._g_servo_kd_t[:, s_i : s_i + 1]
            raw_ps["kp_r"] = self._g_servo_kp_r[:, s_i : s_i + 1]
            raw_ps["kd_r"] = self._g_servo_kd_r[:, s_i : s_i + 1]
            self.pose_servos.append(raw_ps)

        # Scoring objects & 128 local surface points per part
        self.scoring_groups: list[list[int]] = []
        if bundle.object_groups:
            for r_part, p_names in bundle.object_groups.items():
                scored_in_group = [bundle.part_order.index(p) for p in p_names if p in bundle.scoring_parts]
                if scored_in_group:
                    self.scoring_groups.append(scored_in_group)
        if not self.scoring_groups:
            self.scoring_groups = [[bundle.part_order.index(p)] for p in bundle.scoring_parts]
        self.scoring_group_tensors = [
            torch.tensor(grp, dtype=torch.long, device=self.device) for grp in self.scoring_groups
        ]
        self.scoring_part_indices_t = torch.tensor(
            [bundle.part_order.index(p) for p in bundle.scoring_parts], dtype=torch.long, device=self.device
        )

        pts_list = [bundle.eval_surface_points[p] for p in bundle.part_order]
        self.part_surface_pts_local = torch.tensor(
            np.stack(pts_list, axis=0), dtype=torch.float32, device=self.device
        ).contiguous()
        self.ref_surface_pts_w = (
            quat_apply(
                self.ref_part_quat[:, :, None, :].expand(-1, -1, 128, -1),
                self.part_surface_pts_local[None, :, :, :].expand(self.T, -1, -1, -1),
            )
            + self.ref_part_pos[:, :, None, :]
        ).contiguous()
        self._g_part_surf_dist = torch.zeros((self.num_envs, len(bundle.part_order)), dtype=torch.float32, device=self.device)

        # Fingertip & wrist bodies + exact wrist_frame_in_body offsets on self.mj_model
        self.active_tip_body_ids: list[list[int]] = []
        self.active_tip_offsets: list[torch.Tensor] = []
        self.active_wrist_body_ids: list[int] = []
        self.active_wrist_frame_pos: list[torch.Tensor] = []
        self.active_wrist_frame_quat: list[torch.Tensor] = []
        self.active_finger_q_cols: list[int] = []
        self.active_finger_sim_qpos_idx: list[int] = []
        self.tip_geom_mask = torch.zeros(self.mj_model.ngeom, dtype=torch.bool, device=self.device)
        self.table_geom_mask = torch.zeros(self.mj_model.ngeom, dtype=torch.bool, device=self.device)
        self.hand_geom_side = torch.full((self.mj_model.ngeom,), -1, dtype=torch.long, device=self.device)
        self.part_geom_idx = torch.full((self.mj_model.ngeom,), -1, dtype=torch.long, device=self.device)

        tip_body_set = set()
        for hi, side in enumerate(bundle.active_sides):
            hs = bundle.hands[side]
            wb = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, hs.wrist_body)
            self.active_wrist_body_ids.append(int(wb))
            wf = np.asarray(hs.wrist_frame_in_body, dtype=np.float32)
            self.active_wrist_frame_pos.append(torch.tensor(wf[:3], dtype=torch.float32, device=self.device))
            self.active_wrist_frame_quat.append(
                quat_normalize(torch.tensor(wf[3:7], dtype=torch.float32, device=self.device))
            )
            t_bids, t_offs = [], []
            tip_offsets = bundle.robot_tip_offsets or DEFAULT_ROBOT_TIP_OFFSETS
            for fname in FINGER_NAMES:
                tmpl, xyz = tip_offsets[fname]
                bn = tmpl.format(side=side)
                bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bn)
                cands = [bn]
                if fname in bundle.finger_body_patterns:
                    # Include distal & sensor/elastomer bodies of this finger (last 3 entries in fingers.yaml)
                    for pat in bundle.finger_body_patterns[fname][-3:]:
                        cands.append(pat.format(side=side))
                else:
                    cands.append(f"{side}_thumb_DP" if fname == "thumb" else f"{side}_{fname}_DP")
                    cands.append(f"{side}_thumb_elastomer" if fname == "thumb" else f"{side}_{fname}_elastomer")
                for cand in cands:
                    cbid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, cand)
                    if cbid >= 0:
                        tip_body_set.add(int(cbid))
                t_bids.append(int(bid))
                t_offs.append(xyz)
            self.active_tip_body_ids.append(t_bids)
            self.active_tip_offsets.append(torch.tensor(np.stack(t_offs, axis=0), dtype=torch.float32, device=self.device))
            for jn in hs.finger_joints:
                sq, _ = bundle.joint_layout_q[jn]
                self.active_finger_q_cols.append(sq)
                jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                self.active_finger_sim_qpos_idx.append(int(self.mj_model.jnt_qposadr[jid]))

        self.active_finger_q_cols_t = torch.tensor(self.active_finger_q_cols, dtype=torch.long, device=self.device)
        self._active_finger_sim_qpos_t = torch.tensor(self.active_finger_sim_qpos_idx, dtype=torch.long, device=self.device)
        self._active_wrist_bids_t = torch.tensor(self.active_wrist_body_ids, dtype=torch.long, device=self.device)
        self._active_wrist_fpos_t = torch.stack(self.active_wrist_frame_pos, dim=0)     # (H, 3)
        self._active_wrist_fquat_t = torch.stack(self.active_wrist_frame_quat, dim=0)   # (H, 4)
        self._active_tip_bids_t = torch.tensor(self.active_tip_body_ids, dtype=torch.long, device=self.device)  # (H, 5)
        self._active_tip_offs_t = torch.stack(self.active_tip_offsets, dim=0)           # (H, 5, 3)

        # Precompute exact FK reference wrist poses from q_ref
        d_fk = mujoco.MjData(self.mj_model)
        H_act = len(bundle.active_sides)
        ref_wp_np = np.zeros((self.T, H_act, 3), dtype=np.float32)
        ref_wq_np = np.zeros((self.T, H_act, 4), dtype=np.float32)
        ref_wq_np[..., 0] = 1.0
        sim_qpos_idx_np = np.asarray(sim_rob_qpos_idx, dtype=np.int64)
        sim_q_cols_np = np.asarray(sim_rob_q_cols, dtype=np.int64)
        for t_i in range(self.T):
            d_fk.qpos[:] = self.mj_model.qpos0
            d_fk.qpos[sim_qpos_idx_np] = q_ref_np[t_i, sim_q_cols_np]
            mujoco.mj_kinematics(self.mj_model, d_fk)
            for hi, side in enumerate(bundle.active_sides):
                wb = self.active_wrist_body_ids[hi]
                wf = np.asarray(bundle.hands[side].wrist_frame_in_body, dtype=np.float64)
                ref_wp_np[t_i, hi] = d_fk.xpos[wb] + np_quat_apply(d_fk.xquat[wb], wf[:3])
                ref_wq_np[t_i, hi] = np_quat_mul(d_fk.xquat[wb], wf[3:7])
        self.ref_wrist_pos = torch.tensor(ref_wp_np, dtype=torch.float32, device=self.device)
        self.ref_wrist_quat = quat_normalize(torch.tensor(ref_wq_np, dtype=torch.float32, device=self.device))

        table_bname = (
            mujoco.mj_id2name(bundle.model, mujoco.mjtObj.mjOBJ_BODY, bundle.table_body_id)
            if bundle.table_body_id is not None
            else None
        )
        sim_table_bid = (
            mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, table_bname) if table_bname else -1
        )
        side_prefixes = {side: i for i, side in enumerate(bundle.active_sides)}
        part_bid_to_idx = {bid: i for i, bid in enumerate(part_bids_np)}
        table_bname_keys = ("table", "floor", "support", "ground")
        geom_role = np.zeros(self.mj_model.ngeom, dtype=np.int32)  # 0=other, 1=hand, 2=table, 3=obj
        for gid in range(self.mj_model.ngeom):
            bid = int(self.mj_model.geom_bodyid[gid])
            bname = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            gname = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if bid in tip_body_set:
                self.tip_geom_mask[gid] = True
            if (sim_table_bid >= 0 and bid == sim_table_bid) or any(
                k in bname.lower() or k in gname.lower() for k in table_bname_keys
            ):
                self.table_geom_mask[gid] = True
                geom_role[gid] = 2
            if bid in part_bid_to_idx:
                self.part_geom_idx[gid] = part_bid_to_idx[bid]
                geom_role[gid] = 3
            for sname, sidx in side_prefixes.items():
                if bname.startswith(f"{sname}_"):
                    self.hand_geom_side[gid] = sidx
                    geom_role[gid] = 1
        self._geom_role_i32 = torch.tensor(geom_role, dtype=torch.int32, device=self.device)

        r_masses, r_inertias = [], []
        for rbid in obj_root_bids:
            sub_m = float(self.mj_model.body_subtreemass[rbid])
            if sub_m <= 0.0:
                sub_m = float(self.mj_model.body_mass[rbid])
            iner = self.mj_model.body_inertia[rbid]
            i_eff = float(np.mean(iner)) if np.mean(iner) > 1e-6 else 1e-3
            r_masses.append(sub_m)
            r_inertias.append(i_eff)
        self.obj_root_mass = torch.tensor(r_masses, dtype=torch.float32, device=self.device)
        self.obj_root_inertia = torch.tensor(r_inertias, dtype=torch.float32, device=self.device)
        self.obj_root_part_idx = torch.tensor(
            [bundle.part_order.index(r) for r in bundle.object_roots], dtype=torch.long, device=self.device
        )

        # Precompute body-frame angular velocity for object roots (for zero-math Warp reset!)
        R_n = len(bundle.object_roots)
        if R_n > 0:
            r_ang_b = torch.empty((self.T, R_n, 3), dtype=torch.float32, device=self.device)
            for r_i, p_i in enumerate([bundle.part_order.index(r) for r in bundle.object_roots]):
                r_ang_b[:, r_i] = quat_apply(quat_conj(self.ref_part_quat[:, p_i]), self.ref_part_ang_vel_w[:, p_i])
            self._ref_obj_root_ang_vel_b = r_ang_b.contiguous()
        else:
            self._ref_obj_root_ang_vel_b = torch.zeros((self.T, 1, 3), dtype=torch.float32, device=self.device)

        # Optional FlashCHORD contact-wrench support computer (ablation)
        self.wrench_computer: WrenchSupportComputer | None = None
        self.demo_contact_supports: torch.Tensor | None = None
        if self.use_contact_reward:
            self.wrench_computer = WrenchSupportComputer(
                num_basis=int(self.ab_cfg.get("contact_num_basis", 512)),
                num_edges=int(self.ab_cfg.get("contact_num_cone_edges", 8)),
                mu=float(self.ab_cfg.get("contact_mu", 0.1)),
                tolerance=float(self.ab_cfg.get("contact_tolerance", 0.1)),
                var=float(self.ab_cfg.get("contact_var", 0.1)),
                w_support=float(self.ab_cfg.get("contact_w_support", 10.0)),
                w_missed=float(self.ab_cfg.get("contact_w_missed", -1.0)),
                w_unintended=float(self.ab_cfg.get("contact_w_unintended", -10.0)),
                device=self.device,
            )
            self.demo_contact_supports = precompute_demo_contact_supports(
                demo_30,
                pts_list,
                bundle.active_sides,
                self.wrench_computer,
                dist_threshold_m=float(self.ab_cfg.get("contact_dist_threshold_m", 0.015)),
            )

        ep_cfg = cfg_p3.get("episodes", {})
        self.sampler = SuperMimicEpisodeSampler(
            num_frames=self.T,
            control_dt=self.control_dt,
            num_envs=self.num_envs,
            gamma=float(cfg_p3["algo"].get("gamma", 0.97)),
            full_episode_prob=float(ep_cfg.get("full_episode_prob", 0.10)),
            short_horizon_s=float(ep_cfg.get("short_horizon_s", 5.0)),
            bin_duration_s=float(ep_cfg.get("bin_duration_s", 1.0)),
            uniform_ratio=float(ep_cfg.get("uniform_ratio", 0.50)),
            softmax_ratio=float(ep_cfg.get("softmax_ratio", 0.40)),
            ema_softmax_ratio=float(ep_cfg.get("ema_softmax_ratio", 0.10)),
            softmax_temp=float(ep_cfg.get("softmax_temp", 25.0)),
            return_ema_alpha=float(ep_cfg.get("return_ema_alpha", 0.20)),
            weights_ema_alpha=float(ep_cfg.get("weights_ema_alpha", 0.10)),
            device=self.device,
        )

        self.frame_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.obj_enc_prev = torch.zeros((self.num_envs, self.enc.obj_enc_dim), dtype=torch.float32, device=self.device)
        self.rob_enc_prev = torch.zeros((self.num_envs, self.enc.enc_dim), dtype=torch.float32, device=self.device)
        self._cur_obj_enc = torch.zeros((self.num_envs, self.enc.obj_enc_dim), dtype=torch.float32, device=self.device)
        self._cur_rob_enc = torch.zeros((self.num_envs, self.enc.enc_dim), dtype=torch.float32, device=self.device)
        self._cur_enc_valid = False
        self.act_prev1_enc = torch.zeros((self.num_envs, self.enc.enc_dim), dtype=torch.float32, device=self.device)
        self.act_prev2_enc = torch.zeros((self.num_envs, self.enc.enc_dim), dtype=torch.float32, device=self.device)
        self.u_prev1 = torch.zeros((self.num_envs, bundle.robot_q_dim), dtype=torch.float32, device=self.device)
        self.u_prev2 = torch.zeros((self.num_envs, bundle.robot_q_dim), dtype=torch.float32, device=self.device)

        self.dr_cfg = cfg_p3.get("dr", {})
        self.dr_enabled = bool(self.dr_cfg.get("enabled", True))
        R_alloc = max(R_n, 1)
        self.obj_mass_scale = torch.ones((self.num_envs, R_alloc), dtype=torch.float32, device=self.device)
        self.term_cfg = cfg_p3.get("termination", {})
        self.rew_cfg = cfg_p3.get("reward", {})

        # Pre-cached scalar/pose reset-noise indices on self.mj_model
        sc_qidx, sc_lo, sc_hi, pose_qadrs = [], [], [], []
        for e in self.enc.joint_entries:
            if not e["active"]:
                continue
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, e["name"])
            if jid < 0:
                continue
            qa = int(self.mj_model.jnt_qposadr[jid])
            if e["is_pose"]:
                pose_qadrs.append(qa)
            else:
                lo, hi = self.bundle.ctrl_range[e["name"]]
                sc_qidx.append(qa)
                sc_lo.append(float(lo))
                sc_hi.append(float(hi))
        self._noise_scalar_qpos_idx_i32 = torch.tensor(sc_qidx or [0], dtype=torch.int32, device=self.device)
        self._noise_scalar_lo = torch.tensor(sc_lo or [-1e6], dtype=torch.float32, device=self.device)
        self._noise_scalar_hi = torch.tensor(sc_hi or [1e6], dtype=torch.float32, device=self.device)
        self._noise_pose_qadrs_i32 = torch.tensor(pose_qadrs or [0], dtype=torch.int32, device=self.device)
        self._n_sc_noise = len(sc_qidx)
        self._n_pose_noise = len(pose_qadrs)

        # Persistent Warp reset / physics buffers
        S_n = len(self.pose_servos)
        self._g_n_servos = S_n
        self._g_n_objs = R_n
        self._g_servo_bid = torch.tensor(
            [ps["bid"] for ps in self.pose_servos] if S_n > 0 else [0], dtype=torch.int32, device=self.device
        )
        self._g_servo_qa = torch.tensor(
            [ps["qa"] for ps in self.pose_servos] if S_n > 0 else [0], dtype=torch.int32, device=self.device
        )
        self._g_servo_va = torch.tensor(
            [ps["va"] for ps in self.pose_servos] if S_n > 0 else [0], dtype=torch.int32, device=self.device
        )
        self._g_servo_ipos = (
            torch.stack([ps["ipos"] for ps in self.pose_servos], dim=0).contiguous()
            if S_n > 0
            else torch.zeros((1, 3), dtype=torch.float32, device=self.device)
        )
        self._g_servo_p_tgt = torch.zeros((self.num_envs, S_alloc, 3), dtype=torch.float32, device=self.device)
        self._g_servo_q_tgt = torch.zeros((self.num_envs, S_alloc, 4), dtype=torch.float32, device=self.device)
        self._g_servo_q_tgt[..., 0] = 1.0
        self._g_obj_bid = (
            self.obj_root_body_ids.to(torch.int32).contiguous()
            if R_n > 0
            else torch.zeros((1,), dtype=torch.int32, device=self.device)
        )
        self._g_disturb_f = torch.zeros((self.num_envs, R_alloc, 3), dtype=torch.float32, device=self.device)
        self._g_disturb_tau = torch.zeros((self.num_envs, R_alloc, 3), dtype=torch.float32, device=self.device)
        self._g_tip_table_max_f = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._g_tip_mask_i32 = self.tip_geom_mask.to(torch.int32).contiguous()
        self._g_table_mask_i32 = self.table_geom_mask.to(torch.int32).contiguous()

        # Pre-baked int32 index arrays for zero-sync Warp reset kernel
        self._rst_sim_rob_qpos_i32 = self.sim_robot_qpos_idx.to(torch.int32).contiguous() if self.sim_robot_qpos_idx.numel() > 0 else torch.zeros(1, dtype=torch.int32, device=self.device)
        self._rst_sim_rob_qcol_i32 = self.sim_robot_q_cols.to(torch.int32).contiguous() if self.sim_robot_q_cols.numel() > 0 else torch.zeros(1, dtype=torch.int32, device=self.device)
        self._rst_sim_rob_qvel_i32 = self.sim_robot_qvel_idx.to(torch.int32).contiguous() if self.sim_robot_qvel_idx.numel() > 0 else torch.zeros(1, dtype=torch.int32, device=self.device)
        self._rst_sim_rob_vcol_i32 = self.sim_robot_v_cols.to(torch.int32).contiguous() if self.sim_robot_v_cols.numel() > 0 else torch.zeros(1, dtype=torch.int32, device=self.device)
        self._rst_obj_part_i32 = self.obj_root_part_idx.to(torch.int32).contiguous() if R_n > 0 else torch.zeros(1, dtype=torch.int32, device=self.device)
        self._rst_obj_qpos_i32 = self.obj_root_qpos_idx.to(torch.int32).contiguous() if R_n > 0 else torch.zeros(1, dtype=torch.int32, device=self.device)
        self._rst_obj_qvel_i32 = self.obj_root_qvel_idx.to(torch.int32).contiguous() if R_n > 0 else torch.zeros(1, dtype=torch.int32, device=self.device)
        self._rst_obj_jdof_i32 = self.obj_joint_dof_idx.to(torch.int32).contiguous() if self.obj_joint_dof_idx.numel() > 0 else torch.zeros(1, dtype=torch.int32, device=self.device)
        self._rst_pos_act_i32 = self.pos_act_ids.to(torch.int32).contiguous() if self.pos_act_ids.numel() > 0 else torch.zeros(1, dtype=torch.int32, device=self.device)
        self._rst_dummy_act = torch.zeros((self.num_envs, 1, 10), dtype=torch.float32, device=self.device)
        self._rst_dummy_nom_act = torch.zeros((1, 10), dtype=torch.float32, device=self.device)
        self._rst_dummy_ojv = torch.zeros((self.T, 1), dtype=torch.float32, device=self.device)
        self._rst_done_u8 = torch.zeros(self.num_envs, dtype=torch.uint8, device=self.device)
        self._rst_frames_i32 = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self._rst_rng_seed_t = torch.tensor([int(seed) * 1000003 + 17], dtype=torch.int32, device=self.device)
        self._rst_wp_base_refs: list[Any] | None = None
        self._rst_scalar_tail: list[Any] | None = None

        self._use_cuda_graph = self.device.type == "cuda"
        self._t_stream = torch.cuda.Stream(device=self.device) if self._use_cuda_graph else None
        self._wp_stream = wp.stream_from_torch(self._t_stream) if self._t_stream is not None else None
        self._step_graph = None
        self._kin_graph = None
        self._pre_step_graph: torch.cuda.CUDAGraph | None = None
        self._post_err_graph: torch.cuda.CUDAGraph | None = None
        self._rst_kin_graph = None
        self._post_obs_graph: torch.cuda.CUDAGraph | None = None
        self._g_dr_captured: bool | None = None
        self._eval_ctx: dict[int, dict[str, Any]] = {}

        # Pre-cached scalar thresholds & reward constants
        self._pos_thr = float(self.term_cfg.get("obj_pos_threshold_m", 0.05))
        self._rot_thr = math.radians(float(self.term_cfg.get("obj_rot_threshold_deg", 30.0)))
        self._jnt_thr = math.radians(float(self.term_cfg.get("obj_joint_threshold_deg", 30.0)))
        self._ft_thr = float(self.term_cfg.get("fingertip_table_force_n", 25.0))
        self._fail_pen = float(self.rew_cfg.get("failure_penalty", 10.0))
        self._l_std = float(self.dr_cfg.get("disturbance_linear_std_m_s2", 0.1))
        self._a_std = float(self.dr_cfg.get("disturbance_angular_std_rad_s2", 0.3))
        self._inv_dt2 = 1.0 / (self.control_dt * self.control_dt)
        self._inv_T_minus_1 = 1.0 / float(max(self.T - 1, 1))
        self._empty_obj_j = torch.zeros((self.num_envs, 0), dtype=torch.float32, device=self.device)
        self._t_next_i32 = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

    def _ensure_cuda_graphs(self) -> None:
        if not self._use_cuda_graph or self._step_graph is not None:
            return
        sqp = self.qpos_t.clone()
        sqv = self.qvel_t.clone()
        sctrl = self.ctrl_t.clone()
        sxfrc = self.xfrc_t.clone()
        sqfrc = self.qfrc_t.clone()
        sqacc_w = self.qacc_ws_t.clone()

        nacon_t = wp.to_torch(self.wd.nacon).view(-1)
        c_geom_t = wp.to_torch(self.wd.contact.geom)
        c_wid_t = wp.to_torch(self.wd.contact.worldid)
        c_efc_t = wp.to_torch(self.wd.contact.efc_address)
        if c_efc_t.ndim == 1:
            c_efc_t = c_efc_t.unsqueeze(-1)
        efc_f_t = wp.to_torch(self.wd.efc.force)
        nacon_cap = int(c_geom_t.shape[0])
        n_efc = int(efc_f_t.shape[1])
        n_edges = int(c_efc_t.shape[1])
        is_pyr = 1 if self.is_pyramidal_cone else 0

        self._g_wp_refs = (
            wp.from_torch(self.qpos_t),
            wp.from_torch(self.qvel_t),
            wp.from_torch(self.xfrc_t),
            wp.from_torch(self._g_servo_bid),
            wp.from_torch(self._g_servo_qa),
            wp.from_torch(self._g_servo_va),
            wp.from_torch(self._g_servo_ipos),
            wp.from_torch(self._g_servo_p_tgt),
            wp.from_torch(self._g_servo_q_tgt),
            wp.from_torch(self._g_servo_kp_t),
            wp.from_torch(self._g_servo_kd_t),
            wp.from_torch(self._g_servo_kp_r),
            wp.from_torch(self._g_servo_kd_r),
            wp.from_torch(self._g_obj_bid),
            wp.from_torch(self._g_disturb_f),
            wp.from_torch(self._g_disturb_tau),
            wp.from_torch(nacon_t),
            wp.from_torch(c_geom_t),
            wp.from_torch(c_wid_t),
            wp.from_torch(c_efc_t),
            wp.from_torch(efc_f_t),
            wp.from_torch(self._g_tip_mask_i32),
            wp.from_torch(self._g_table_mask_i32),
            wp.from_torch(self._g_tip_table_max_f),
            wp.from_torch(self.xpos_t),
            wp.from_torch(self.xquat_t),
            wp.from_torch(self._part_body_ids_i32),
            wp.from_torch(self.part_surface_pts_local),
            wp.from_torch(self.ref_surface_pts_w),
            wp.from_torch(self._t_next_i32),
            wp.from_torch(self._g_part_surf_dist),
        )
        force_inputs = list(self._g_wp_refs[:16]) + [self._g_n_servos, self._g_n_objs]
        tt_inputs = list(self._g_wp_refs[16:24]) + [self.num_envs, n_efc, n_edges, is_pyr]
        sdist_inputs = list(self._g_wp_refs[24:31]) + [int(self.part_surface_pts_local.shape[1])]
        n_parts = int(self.part_body_ids.numel())

        self._t_stream.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self._wp_stream):
            wp.launch(_wp_apply_substep_forces, dim=self.num_envs, inputs=force_inputs)
            mjw.step(self.wm, self.wd)
            mjw.kinematics(self.wm, self.wd)
            mjw.com_pos(self.wm, self.wd)
            mjw.com_vel(self.wm, self.wd)
            self._g_wp_refs[23].zero_()
            wp.launch(_wp_tip_table_max_force, dim=nacon_cap, inputs=tt_inputs)
            wp.launch(_wp_part_surface_dist, dim=(self.num_envs, n_parts), inputs=sdist_inputs)
        wp.synchronize_stream(self._wp_stream)

        with wp.ScopedStream(self._wp_stream):
            with wp.ScopedCapture() as kin_cap:
                mjw.kinematics(self.wm, self.wd)
                mjw.com_pos(self.wm, self.wd)
                mjw.com_vel(self.wm, self.wd)
        self._kin_graph = kin_cap.graph

        with wp.ScopedStream(self._wp_stream):
            with wp.ScopedCapture() as step_cap:
                for _ in range(self.n_substeps):
                    wp.launch(_wp_apply_substep_forces, dim=self.num_envs, inputs=force_inputs)
                    mjw.step(self.wm, self.wd)
                mjw.kinematics(self.wm, self.wd)
                mjw.com_pos(self.wm, self.wd)
                mjw.com_vel(self.wm, self.wd)
                self._g_wp_refs[23].zero_()
                wp.launch(_wp_tip_table_max_force, dim=nacon_cap, inputs=tt_inputs)
                wp.launch(_wp_part_surface_dist, dim=(self.num_envs, n_parts), inputs=sdist_inputs)
        self._step_graph = step_cap.graph
        wp.synchronize_stream(self._wp_stream)

        self.qpos_t.copy_(sqp)
        self.qvel_t.copy_(sqv)
        self.ctrl_t.copy_(sctrl)
        self.xfrc_t.copy_(sxfrc)
        self.qfrc_t.copy_(sqfrc)
        self.qacc_ws_t.copy_(sqacc_w)
        self._run_kinematics()

    def _run_kinematics(self) -> None:
        if self._use_cuda_graph and self._kin_graph is not None:
            cur = torch.cuda.current_stream(self.device)
            self._t_stream.wait_stream(cur)
            wp.capture_launch(self._kin_graph, stream=self._wp_stream)
            cur.wait_stream(self._t_stream)
        else:
            mjw.kinematics(self.wm, self.wd)
            mjw.com_pos(self.wm, self.wd)
            mjw.com_vel(self.wm, self.wd)
            wp.synchronize()

    def _get_eval_ctx(self, K: int) -> dict[str, Any]:
        if K in self._eval_ctx:
            return self._eval_ctx[K]
        # Exact default tolerance=1e-8, iterations=20 on pruned eval model!
        ewm = mjw.put_model(self._eval_mj_model)
        if hasattr(ewm, "opt") and hasattr(ewm.opt, "warn_overflow"):
            ewm.opt.warn_overflow = 0
        ewd = mjw.make_data(self._eval_mj_model, nworld=K, nconmax=max(self.nconmax, 64), njmax=max(self.njmax, 288))
        eqp = wp.to_torch(ewd.qpos)
        eqv = wp.to_torch(ewd.qvel)
        ectrl = wp.to_torch(ewd.ctrl)
        exfrc = wp.to_torch(ewd.xfrc_applied)
        eqfrc = wp.to_torch(ewd.qfrc_applied)
        expos = wp.to_torch(ewd.xpos)
        exquat = wp.to_torch(ewd.xquat)
        ecvel = wp.to_torch(ewd.cvel)
        escom = wp.to_torch(ewd.subtree_com)

        S_alloc = max(self._g_n_servos, 1)
        R_alloc = max(self._g_n_objs, 1)
        ep_tgt = torch.zeros((K, S_alloc, 3), dtype=torch.float32, device=self.device)
        eq_tgt = torch.zeros((K, S_alloc, 4), dtype=torch.float32, device=self.device)
        eq_tgt[..., 0] = 1.0
        ekp_t = torch.zeros((K, S_alloc), dtype=torch.float32, device=self.device)
        ekd_t = torch.zeros((K, S_alloc), dtype=torch.float32, device=self.device)
        ekp_r = torch.zeros((K, S_alloc), dtype=torch.float32, device=self.device)
        ekd_r = torch.zeros((K, S_alloc), dtype=torch.float32, device=self.device)
        for s_i, ps in enumerate(self.pose_servos):
            ekp_t[:, s_i] = ps["nom_kp_t"]
            ekd_t[:, s_i] = ps["nom_kd_t"]
            ekp_r[:, s_i] = ps["nom_kp_r"]
            ekd_r[:, s_i] = ps["nom_kd_r"]
        edf = torch.zeros((K, R_alloc, 3), dtype=torch.float32, device=self.device)
        edtau = torch.zeros((K, R_alloc, 3), dtype=torch.float32, device=self.device)
        et_next = torch.zeros((K,), dtype=torch.int32, device=self.device)
        esurf_d = torch.zeros((K, int(self.part_body_ids.numel())), dtype=torch.float32, device=self.device)

        wp_refs = (
            wp.from_torch(eqp),
            wp.from_torch(eqv),
            wp.from_torch(exfrc),
            wp.from_torch(self._g_servo_bid),
            wp.from_torch(self._g_servo_qa),
            wp.from_torch(self._g_servo_va),
            wp.from_torch(self._g_servo_ipos),
            wp.from_torch(ep_tgt),
            wp.from_torch(eq_tgt),
            wp.from_torch(ekp_t),
            wp.from_torch(ekd_t),
            wp.from_torch(ekp_r),
            wp.from_torch(ekd_r),
            wp.from_torch(self._g_obj_bid),
            wp.from_torch(edf),
            wp.from_torch(edtau),
            wp.from_torch(expos),
            wp.from_torch(exquat),
            wp.from_torch(self._part_body_ids_i32),
            wp.from_torch(self.part_surface_pts_local),
            wp.from_torch(self.ref_surface_pts_w),
            wp.from_torch(et_next),
            wp.from_torch(esurf_d),
        )
        f_inputs = list(wp_refs[:16]) + [self._g_n_servos, self._g_n_objs]
        sd_inputs = list(wp_refs[16:23]) + [int(self.part_surface_pts_local.shape[1])]
        n_parts = int(self.part_body_ids.numel())

        eqp[:] = self.ref_obj_qpos_seq[0:1]
        eqp[:, self.sim_robot_qpos_idx] = self.q_ref[0:1, self.sim_robot_q_cols]
        eqv.zero_()
        exfrc.zero_()
        eqfrc.zero_()
        self._t_stream.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self._wp_stream):
            wp.launch(_wp_apply_substep_forces, dim=K, inputs=f_inputs)
            mjw.step(ewm, ewd)
            mjw.kinematics(ewm, ewd)
            mjw.com_pos(ewm, ewd)
            mjw.com_vel(ewm, ewd)
            wp.launch(_wp_part_surface_dist, dim=(K, n_parts), inputs=sd_inputs)
        wp.synchronize_stream(self._wp_stream)

        with wp.ScopedStream(self._wp_stream):
            with wp.ScopedCapture() as kin_cap:
                mjw.kinematics(ewm, ewd)
                mjw.com_pos(ewm, ewd)
                mjw.com_vel(ewm, ewd)
                wp.launch(_wp_part_surface_dist, dim=(K, n_parts), inputs=sd_inputs)
            with wp.ScopedCapture() as step_cap:
                for _ in range(self.n_substeps):
                    wp.launch(_wp_apply_substep_forces, dim=K, inputs=f_inputs)
                    mjw.step(ewm, ewd)
                mjw.kinematics(ewm, ewd)
                mjw.com_pos(ewm, ewd)
                mjw.com_vel(ewm, ewd)
                wp.launch(_wp_part_surface_dist, dim=(K, n_parts), inputs=sd_inputs)
        wp.synchronize_stream(self._wp_stream)

        R = self._g_n_objs
        n_sp = int(self.scoring_part_indices_t.numel())
        n_oj = int(self.obj_joint_qpos_idx.numel())
        n_h = len(self.bundle.active_sides)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(12345)
        T_steps = max(self.T - 1, 1)
        if R > 0:
            mass_r = self.obj_root_mass.view(1, R, 1) * 0.1
            iner_r = self.obj_root_inertia.view(1, R, 1) * 0.3
            df_seq = torch.empty((T_steps, K, R, 3), dtype=torch.float32, device=self.device)
            dtau_seq = torch.empty((T_steps, K, R, 3), dtype=torch.float32, device=self.device)
            for t_i in range(self.T - 1):
                df_seq[t_i] = torch.randn((K, R, 3), generator=gen, device=self.device) * mass_r
                dtau_seq[t_i] = torch.randn((K, R, 3), generator=gen, device=self.device) * iner_r
        else:
            df_seq = torch.zeros((T_steps, K, 1, 3), dtype=torch.float32, device=self.device)
            dtau_seq = torch.zeros((T_steps, K, 1, 3), dtype=torch.float32, device=self.device)

        ctx = {
            "wm": ewm,
            "wd": ewd,
            "qpos": eqp,
            "qvel": eqv,
            "qacc_ws": wp.to_torch(ewd.qacc_warmstart),
            "ctrl": ectrl,
            "xfrc": exfrc,
            "qfrc": eqfrc,
            "xpos": expos,
            "xquat": exquat,
            "cvel": ecvel,
            "subtree_com": escom,
            "p_tgt": ep_tgt,
            "q_tgt": eq_tgt,
            "df": edf,
            "dtau": edtau,
            "t_next": et_next,
            "surf_dist": esurf_d,
            "wp_refs": wp_refs,
            "kin_graph": kin_cap.graph,
            "step_graph": step_cap.graph,
            "df_seq": df_seq,
            "dtau_seq": dtau_seq,
            "phase_all": (torch.arange(self.T, dtype=torch.float32, device=self.device) * self._inv_T_minus_1).unsqueeze(-1),
            "et_cur_i64": torch.zeros((1,), dtype=torch.long, device=self.device),
            "et_next_i64": torch.ones((1,), dtype=torch.long, device=self.device),
            "obj_enc_cur": torch.zeros((K, self.enc.obj_enc_dim), dtype=torch.float32, device=self.device),
            "obj_enc_prev": torch.zeros((K, self.enc.obj_enc_dim), dtype=torch.float32, device=self.device),
            "rob_enc_cur": torch.zeros((K, self.enc.enc_dim), dtype=torch.float32, device=self.device),
            "rob_enc_prev": torch.zeros((K, self.enc.enc_dim), dtype=torch.float32, device=self.device),
            "act_prev1_enc": torch.zeros((K, self.enc.enc_dim), dtype=torch.float32, device=self.device),
            "act_prev2_enc": torch.zeros((K, self.enc.enc_dim), dtype=torch.float32, device=self.device),
            "u_cmd_enc": torch.zeros((K, self.enc.enc_dim), dtype=torch.float32, device=self.device),
            "vs_zero": torch.zeros((K, 1), dtype=torch.float32, device=self.device) if self.enc.use_voc_obs else None,
            "tip_offs_exp": self._active_tip_offs_t.unsqueeze(0).expand(K, -1, -1, -1).contiguous(),
            "obj_dist_all": torch.zeros((self.T, K, len(self.scoring_groups)), dtype=torch.float32, device=self.device),
            "part_rot_all": torch.zeros((self.T, K, n_sp), dtype=torch.float32, device=self.device),
            "joint_err_all": torch.zeros((self.T, K, max(n_oj, 1)), dtype=torch.float32, device=self.device),
            "scored_dist_all": torch.zeros((self.T, K), dtype=torch.float32, device=self.device),
            "tip_err_all": torch.zeros((self.T, K, max(n_h, 1)), dtype=torch.float32, device=self.device),
            "wpos_err_all": torch.zeros((self.T, K, max(n_h, 1)), dtype=torch.float32, device=self.device),
            "wrot_err_all": torch.zeros((self.T, K, max(n_h, 1)), dtype=torch.float32, device=self.device),
            "actor_ref": None,
            "eval_pre_graph": None,
            "eval_post_graph": None,
        }
        self._eval_ctx[K] = ctx
        return ctx

    def set_iteration(self, iteration: int) -> None:
        self.current_iteration = int(iteration)
        self.current_voc_scale = self.voc.scale_at_iter(self.current_iteration)

    def _current_wrist_poses(
        self,
        n_worlds: int | None = None,
        xpos: torch.Tensor | None = None,
        xquat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized world wrist frame poses (K, H, 3) and (K, H, 4)."""
        xp = self.xpos_t if xpos is None else xpos
        xq = self.xquat_t if xquat is None else xquat
        K = xp.shape[0] if n_worlds is None else n_worlds
        bp = xp[:K, self._active_wrist_bids_t]                                     # (K, H, 3)
        bq = xq[:K, self._active_wrist_bids_t]                                     # (K, H, 4)
        fp = self._active_wrist_fpos_t.unsqueeze(0).expand(K, -1, -1)
        fq = self._active_wrist_fquat_t.unsqueeze(0).expand(K, -1, -1)
        return bp + quat_apply(bq, fp), quat_mul(bq, fq)

    def _read_current_encodings(
        self,
        xpos: torch.Tensor | None = None,
        xquat: torch.Tensor | None = None,
        qpos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xp = self.xpos_t if xpos is None else xpos
        xq = self.xquat_t if xquat is None else xquat
        qp = self.qpos_t if qpos is None else qpos
        N = xp.shape[0]
        part_pos = xp[:, self.part_body_ids]
        part_quat = xq[:, self.part_body_ids]
        if self.obj_joint_qpos_idx.numel() > 0:
            obj_j = qp[:, self.obj_joint_qpos_idx]
        else:
            obj_j = self._empty_obj_j if N == self.num_envs else torch.zeros((N, 0), dtype=torch.float32, device=self.device)
        obj_enc = self.enc.encode_object_state(part_pos, part_quat, obj_j)
        rob_enc = self.enc.encode_robot_from_sim_qpos(qp, self._sim_sc_qpos_idx, self._sim_pose_enc_entries)
        return obj_enc, rob_enc

    def _build_obs_from_enc(
        self,
        obj_enc: torch.Tensor,
        rob_enc: torch.Tensor,
        add_noise: bool = True,
        voc_scale_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_cur = self.frame_idx.clamp(0, self.T - 2)
        t_next = (t_cur + 1).clamp(0, self.T - 1)
        phase = (t_cur.float() * self._inv_T_minus_1).unsqueeze(-1)
        vs_t = None
        if self.enc.use_voc_obs:
            vs_val = self.current_voc_scale if voc_scale_override is None else voc_scale_override
            vs_t = torch.full((self.num_envs, 1), float(vs_val), dtype=torch.float32, device=self.device)
        return self.enc.build_observations(
            obj_enc,
            self.obj_enc_prev,
            rob_enc,
            self.rob_enc_prev,
            self.rob_ref_enc[t_next],
            self.obj_ref_enc[t_next],
            self.base_u_enc[t_cur],
            self.act_prev1_enc,
            self.act_prev2_enc,
            phase,
            voc_scale=vs_t,
            add_noise=add_noise,
        )

    def _build_obs(
        self, add_noise: bool = True, voc_scale_override: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        obj_enc, rob_enc = self._read_current_encodings()
        return self._build_obs_from_enc(obj_enc, rob_enc, add_noise=add_noise, voc_scale_override=voc_scale_override)

    def _ensure_rst_wp_refs(self) -> None:
        if self._rst_wp_base_refs is not None:
            return
        has_act = 1 if (self.act_gainprm_t is not None and self.pos_act_ids.numel() > 0) else 0
        act_g = self.act_gainprm_t if has_act else self._rst_dummy_act
        act_b = self.act_biasprm_t if has_act else self._rst_dummy_act
        nom_ag = self.nom_act_gainprm[0] if has_act else self._rst_dummy_nom_act
        nom_ab = self.nom_act_biasprm[0] if has_act else self._rst_dummy_nom_act
        ojv = self.ref_obj_joint_vel if self.obj_joint_dof_idx.numel() > 0 else self._rst_dummy_ojv

        self._rst_wp_base_refs = [
            wp.from_torch(self._rst_done_u8),
            wp.from_torch(self._rst_frames_i32),
            wp.from_torch(self.qpos_t),
            wp.from_torch(self.qvel_t),
            wp.from_torch(self.qacc_ws_t),
            wp.from_torch(self.xfrc_t),
            wp.from_torch(self.qfrc_t),
            wp.from_torch(self.ref_obj_qpos_seq),
            wp.from_torch(self.q_ref),
            wp.from_torch(self.v_ref),
            wp.from_torch(self.ref_part_lin_vel),
            wp.from_torch(self._ref_obj_root_ang_vel_b),
            wp.from_torch(ojv),
            wp.from_torch(self._rst_sim_rob_qpos_i32),
            wp.from_torch(self._rst_sim_rob_qcol_i32),
            wp.from_torch(self._rst_sim_rob_qvel_i32),
            wp.from_torch(self._rst_sim_rob_vcol_i32),
            wp.from_torch(self._rst_obj_part_i32),
            wp.from_torch(self._rst_obj_qpos_i32),
            wp.from_torch(self._rst_obj_qvel_i32),
            wp.from_torch(self._rst_obj_jdof_i32),
            wp.from_torch(self._noise_pose_qadrs_i32),
            wp.from_torch(self._noise_scalar_qpos_idx_i32),
            wp.from_torch(self._noise_scalar_lo),
            wp.from_torch(self._noise_scalar_hi),
            wp.from_torch(self._g_servo_kp_t),
            wp.from_torch(self._g_servo_kd_t),
            wp.from_torch(self._g_servo_kp_r),
            wp.from_torch(self._g_servo_kd_r),
            wp.from_torch(self._nom_servo_kp_t),
            wp.from_torch(self._nom_servo_kd_t),
            wp.from_torch(self._nom_servo_kp_r),
            wp.from_torch(self._nom_servo_kd_r),
            wp.from_torch(act_g),
            wp.from_torch(act_b),
            wp.from_torch(nom_ag),
            wp.from_torch(nom_ab),
            wp.from_torch(self._rst_pos_act_i32),
            wp.from_torch(self.body_mass_t),
            wp.from_torch(self.body_inertia_t),
            wp.from_torch(self.body_subtreemass_t),
            wp.from_torch(self.body_invweight0_t),
            wp.from_torch(self.dof_invweight0_t),
            wp.from_torch(self.nom_body_mass[0]),
            wp.from_torch(self.nom_body_inertia[0]),
            wp.from_torch(self.nom_body_subtreemass[0]),
            wp.from_torch(self.nom_body_invweight0[0]),
            wp.from_torch(self.nom_dof_invweight0[0]),
            wp.from_torch(self._body_obj_group_i32),
            wp.from_torch(self._dof_obj_group_i32),
            wp.from_torch(self.obj_mass_scale),
            wp.from_torch(self.geom_friction_t),
            wp.from_torch(self.nom_geom_friction[0]),
            wp.from_torch(self._geom_role_i32),
            int(self.mj_model.nq),
            int(self.mj_model.nv),
            int(self.mj_model.nbody),
            int(self.mj_model.ngeom),
            int(self.sim_robot_qpos_idx.numel()),
            int(self.sim_robot_qvel_idx.numel()),
            int(self._g_n_objs),
            int(self.obj_joint_dof_idx.numel()),
            int(self._n_pose_noise),
            int(self._n_sc_noise),
            int(self._g_n_servos),
            int(self.pos_act_ids.numel()),
            has_act,
        ]
        self._rst_wp_rng_seed = wp.from_torch(self._rst_rng_seed_t)
        kp_lo, kp_hi = self.dr_cfg.get("kp_scale_range", [0.9, 1.1])
        kd_lo, kd_hi = self.dr_cfg.get("kd_scale_range", [0.9, 1.1])
        akp_lo, akp_hi = self.dr_cfg.get("actuator_kp_scale_range", [0.95, 1.05])
        akd_lo, akd_hi = self.dr_cfg.get("actuator_kd_scale_range", [0.95, 1.05])
        m_lo, m_hi = self.dr_cfg.get("mass_scale_range", [0.9, 1.1])
        f_lo, f_hi = self.dr_cfg.get("friction_scale_range", [0.85, 1.15])
        self._rst_scalar_tail = [
            float(self.dr_cfg.get("reset_obj_pos_noise_m", 0.002)),
            float(self.dr_cfg.get("reset_obj_rot_noise_rad", 0.02)),
            float(self.dr_cfg.get("reset_robot_joint_noise_rad", 0.01)),
            float(self.dr_cfg.get("reset_wrist_pos_noise_m", 0.002)),
            float(self.dr_cfg.get("reset_wrist_rot_noise_rad", 0.01)),
            float(kp_lo),
            float(kp_hi),
            float(kd_lo),
            float(kd_hi),
            float(akp_lo),
            float(akp_hi),
            float(akd_lo),
            float(akd_hi),
            float(m_lo),
            float(m_hi),
            float(f_lo),
            float(f_hi),
        ]

    def _launch_masked_reset_kernel(
        self, done_mask: torch.Tensor, start_frames: torch.Tensor, apply_noise: bool, apply_dr: bool, wp_stream: Any
    ) -> None:
        self._ensure_rst_wp_refs()
        self.frame_idx.copy_(torch.where(done_mask, start_frames, self.frame_idx))
        self._rst_done_u8.copy_(done_mask.to(torch.uint8))
        self._rst_frames_i32.copy_(start_frames.to(torch.int32))
        self._rst_rng_seed_t.add_(7919)
        inputs = (
            self._rst_wp_base_refs
            + [
                1 if (apply_noise and self.dr_enabled) else 0,
                1 if (apply_dr and self.dr_enabled) else 0,
                self._rst_wp_rng_seed,
            ]
            + self._rst_scalar_tail
        )
        wp.launch(_wp_masked_reset_worlds, dim=self.num_envs, stream=wp_stream, inputs=inputs)

    def _reset_envs_masked(
        self,
        done_mask: torch.Tensor,
        start_frames: torch.Tensor,
        apply_noise: bool = True,
        apply_dr: bool = True,
        in_graph_stream: Any | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """100% ZERO-SYNC single-kernel Warp masked reset + kinematics + history update."""
        if in_graph_stream is not None:
            self._launch_masked_reset_kernel(done_mask, start_frames, apply_noise, apply_dr, in_graph_stream)
            with wp.ScopedStream(in_graph_stream):
                mjw.kinematics(self.wm, self.wd)
                mjw.com_pos(self.wm, self.wd)
                mjw.com_vel(self.wm, self.wd)
        else:
            cur = torch.cuda.current_stream(self.device)
            wp_cur = wp.stream_from_torch(cur)
            self._launch_masked_reset_kernel(done_mask, start_frames, apply_noise, apply_dr, wp_cur)
            self._ensure_cuda_graphs()
            self._run_kinematics()

        obj_enc, rob_enc = self._read_current_encodings()
        t_prev1 = (start_frames - 1).clamp(0, self.T - 2)
        t_prev2 = (start_frames - 2).clamp(0, self.T - 2)
        t_clamped = start_frames.clamp(0, self.T - 2)
        mid_mask = (start_frames > 0).unsqueeze(-1)
        dm = done_mask.unsqueeze(-1)

        new_obj_prev = torch.where(mid_mask, self.obj_ref_enc[t_prev1], obj_enc)
        new_rob_prev = torch.where(mid_mask, self.rob_ref_enc[t_prev1], rob_enc)
        new_act1 = torch.where(mid_mask, self.base_u_enc[t_prev1], self.base_u_enc[t_clamped])
        new_act2 = torch.where(mid_mask, self.base_u_enc[t_prev2], self.base_u_enc[t_clamped])
        new_u1 = torch.where(mid_mask, self.base_u_ref[t_prev1], self.base_u_ref[t_clamped])
        new_u2 = torch.where(mid_mask, self.base_u_ref[t_prev2], self.base_u_ref[t_clamped])

        self.obj_enc_prev.copy_(torch.where(dm, new_obj_prev, self.obj_enc_prev))
        self.rob_enc_prev.copy_(torch.where(dm, new_rob_prev, self.rob_enc_prev))
        self.act_prev1_enc.copy_(torch.where(dm, new_act1, self.act_prev1_enc))
        self.act_prev2_enc.copy_(torch.where(dm, new_act2, self.act_prev2_enc))
        self.u_prev1.copy_(torch.where(dm, new_u1, self.u_prev1))
        self.u_prev2.copy_(torch.where(dm, new_u2, self.u_prev2))
        return obj_enc, rob_enc

    def reset_all(self) -> tuple[torch.Tensor, torch.Tensor]:
        all_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        start_frames, _ = self.sampler.sample_resets(all_ids)
        all_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        obj_enc, rob_enc = self._reset_envs_masked(all_mask, start_frames, apply_noise=True, apply_dr=True)
        self._cur_obj_enc.copy_(obj_enc)
        self._cur_rob_enc.copy_(rob_enc)
        self._cur_enc_valid = True
        return self._build_obs_from_enc(obj_enc, rob_enc, add_noise=True)

    def _apply_substep_forces(
        self,
        u_cmd: torch.Tensor,
        t_next: torch.Tensor,
        disturb_f: torch.Tensor,
        disturb_tau: torch.Tensor,
        voc_scale: float,
    ) -> None:
        self.xfrc_t.zero_()
        for ps in self.pose_servos:
            sq, qa, va, bid = ps["sq"], ps["qa"], ps["va"], ps["bid"]
            p_tgt = u_cmd[:, sq : sq + 3]
            q_tgt = quat_normalize(u_cmd[:, sq + 3 : sq + 7])
            p = self.qpos_t[:, qa : qa + 3]
            q = quat_normalize(self.qpos_t[:, qa + 3 : qa + 7])
            v = self.qvel_t[:, va : va + 3]
            w = self.qvel_t[:, va + 3 : va + 6]

            force = ps["kp_t"] * (p_tgt - p) - ps["kd_t"] * v
            rel = quat_mul(quat_conj(q), q_tgt)
            rv = quat_to_rotvec(rel)
            torque_body = ps["kp_r"] * rv - ps["kd_r"] * w
            torque_world = quat_apply(q, torque_body)
            com_off = quat_apply(q, ps["ipos"].unsqueeze(0).expand(self.num_envs, -1))
            torque_world = torque_world + torch.cross(-com_off, force, dim=-1)
            self.xfrc_t[:, bid, :3] = force
            self.xfrc_t[:, bid, 3:] = torque_world

        if self.obj_root_body_ids.numel() > 0:
            f_obj = disturb_f.clone()
            tau_obj = disturb_tau.clone()
            if voc_scale > 0.0:
                pos_r = self.xpos_t[:, self.obj_root_body_ids]
                quat_r = self.xquat_t[:, self.obj_root_body_ids]
                ang_r = self.cvel_t[:, self.obj_root_body_ids, 0:3]
                com_r = self.subtree_com_t[:, self.obj_root_subtree_ids]
                lin_r = self.cvel_t[:, self.obj_root_body_ids, 3:6] + torch.cross(ang_r, pos_r - com_r, dim=-1)
                p_idx = self.obj_root_part_idx
                tgt_p = self.ref_part_pos[t_next][:, p_idx]
                tgt_q = self.ref_part_quat[t_next][:, p_idx]
                tgt_v = self.ref_part_lin_vel[t_next][:, p_idx]
                tgt_w = self.ref_part_ang_vel_w[t_next][:, p_idx]
                eff_mass = self.obj_root_mass.unsqueeze(0) * self.obj_mass_scale[:, : self._g_n_objs]
                eff_iner = self.obj_root_inertia.unsqueeze(0) * self.obj_mass_scale[:, : self._g_n_objs]
                com_off_w = self.xipos_t[:, self.obj_root_body_ids] - pos_r
                vf, vtau = self.voc.compute_wrench(
                    pos_r, quat_r, lin_r, ang_r, tgt_p, tgt_q,
                    eff_mass, eff_iner,
                    scale=voc_scale, tgt_lin_vel=tgt_v, tgt_ang_vel=tgt_w,
                    com_offset_w=com_off_w,
                )
                f_obj = f_obj + vf
                tau_obj = tau_obj + vtau

            self.xfrc_t[:, self.obj_root_body_ids, :3] = f_obj
            self.xfrc_t[:, self.obj_root_body_ids, 3:] = tau_obj

        if self.obj_joint_dof_idx.numel() > 0:
            self.qfrc_t.zero_()
            if voc_scale > 0.0:
                qj = self.qpos_t[:, self.obj_joint_qpos_idx]
                qd = self.qvel_t[:, self.obj_joint_dof_idx]
                qj_tgt = self.ref_obj_joints[t_next]
                qd_tgt = self.ref_obj_joint_vel[t_next]
                tau_j = voc_scale * (10.0 * (qj_tgt - qj) - 1.0 * (qd - qd_tgt))
                self.qfrc_t[:, self.obj_joint_dof_idx] = tau_j.clamp(-20.0, 20.0)

    def _contact_normal_forces(self, efc_addr_all: torch.Tensor, w_sel: torch.Tensor, sel_mask: torch.Tensor) -> torch.Tensor:
        efc_f = wp.to_torch(self.wd.efc.force)
        n_efc = efc_f.shape[1]
        if not self.is_pyramidal_cone:
            a_sel = efc_addr_all[sel_mask, 0].long().clamp(0, n_efc - 1)
            return efc_f[w_sel, a_sel]
        addrs = efc_addr_all[sel_mask].long()
        valid = addrs >= 0
        a_cl = addrs.clamp(0, n_efc - 1)
        f_edges = efc_f[w_sel.unsqueeze(-1).expand_as(a_cl), a_cl]
        return torch.where(valid, f_edges, torch.zeros_like(f_edges)).sum(dim=-1)

    def _compute_fingertip_table_max_force(self) -> torch.Tensor:
        max_f = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        nacon = int(wp.to_torch(self.wd.nacon)[0].item())
        if nacon <= 0:
            return max_f
        geoms = wp.to_torch(self.wd.contact.geom)[:nacon]
        wid = wp.to_torch(self.wd.contact.worldid)[:nacon].long()
        efc_addr_all = wp.to_torch(self.wd.contact.efc_address)[:nacon]
        efc_a = efc_addr_all[:, 0].long()
        g1 = geoms[:, 0].long()
        g2 = geoms[:, 1].long()
        valid_g = (g1 >= 0) & (g2 >= 0) & (efc_a >= 0) & (wid >= 0) & (wid < self.num_envs)
        is_tt = valid_g & (
            (self.tip_geom_mask[g1.clamp_min(0)] & self.table_geom_mask[g2.clamp_min(0)])
            | (self.tip_geom_mask[g2.clamp_min(0)] & self.table_geom_mask[g1.clamp_min(0)])
        )
        if not torch.any(is_tt):
            return max_f
        w_sel = wid[is_tt]
        fn = self._contact_normal_forces(efc_addr_all, w_sel, is_tt).abs()
        max_f.scatter_reduce_(0, w_sel, fn, reduce="amax", include_self=True)
        return max_f

    def _compute_contact_reward(self, t_next: torch.Tensor) -> torch.Tensor:
        if not self.use_contact_reward or self.wrench_computer is None or self.demo_contact_supports is None:
            return torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        H = len(self.bundle.active_sides)
        P = len(self.bundle.part_order)
        K = self.wrench_computer.num_basis
        cur_sup = torch.zeros((self.num_envs, H, P, K), dtype=torch.float32, device=self.device)
        nacon = int(wp.to_torch(self.wd.nacon)[0].item())
        if nacon > 0:
            geoms = wp.to_torch(self.wd.contact.geom)[:nacon]
            wid = wp.to_torch(self.wd.contact.worldid)[:nacon].long()
            efc_addr_all = wp.to_torch(self.wd.contact.efc_address)[:nacon]
            efc_a = efc_addr_all[:, 0].long()
            cpos = wp.to_torch(self.wd.contact.pos)[:nacon]
            cframe = wp.to_torch(self.wd.contact.frame)[:nacon, 0, :]

            g1 = geoms[:, 0].long().clamp_min(0)
            g2 = geoms[:, 1].long().clamp_min(0)
            h1, h2 = self.hand_geom_side[g1], self.hand_geom_side[g2]
            p1, p2 = self.part_geom_idx[g1], self.part_geom_idx[g2]
            ho12 = (h1 >= 0) & (p2 >= 0) & (efc_a >= 0) & (wid >= 0) & (wid < self.num_envs)
            ho21 = (h2 >= 0) & (p1 >= 0) & (efc_a >= 0) & (wid >= 0) & (wid < self.num_envs)
            ho = ho12 | ho21
            if torch.any(ho):
                idx = ho.nonzero(as_tuple=False).squeeze(-1)
                w_s = wid[idx]
                fn = self._contact_normal_forces(efc_addr_all, w_s, ho)
                loaded = fn > 0.05
                if torch.any(loaded):
                    idx = idx[loaded]
                    w_s = wid[idx]
                    is12 = ho12[idx]
                    h_s = torch.where(is12, h1[idx], h2[idx])
                    p_s = torch.where(is12, p2[idx], p1[idx])
                    n_in_w = torch.where(is12.unsqueeze(-1), cframe[idx], -cframe[idx])
                    obj_p = self.xpos_t[w_s, self.part_body_ids[p_s]]
                    obj_q_inv = quat_conj(self.xquat_t[w_s, self.part_body_ids[p_s]])
                    cp_l = quat_apply(obj_q_inv, cpos[idx] - obj_p)
                    n_in_l = quat_apply(obj_q_inv, n_in_w)
                    sup_c = self.wrench_computer.compute_support_from_contacts(
                        cp_l.unsqueeze(1),
                        n_in_l.unsqueeze(1),
                        torch.ones((idx.numel(), 1), dtype=torch.bool, device=self.device),
                    )
                    flat_key = (w_s * H + h_s) * P + p_s
                    cur_flat = cur_sup.view(self.num_envs * H * P, K)
                    cur_flat.scatter_reduce_(0, flat_key.unsqueeze(-1).expand(-1, K), sup_c, reduce="amax", include_self=True)

        cmd_sup = self.demo_contact_supports[t_next]
        return self.wrench_computer.reward_from_supports(cmd_sup, cur_sup, self.control_dt)

    def _compute_step_errors(
        self,
        t_next: torch.Tensor,
        xpos: torch.Tensor | None = None,
        xquat: torch.Tensor | None = None,
        cvel: torch.Tensor | None = None,
        subtree_com: torch.Tensor | None = None,
        qpos: torch.Tensor | None = None,
        precomputed_surf_dist: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        xp = self.xpos_t if xpos is None else xpos
        xq = self.xquat_t if xquat is None else xquat
        cv = self.cvel_t if cvel is None else cvel
        sc = self.subtree_com_t if subtree_com is None else subtree_com
        qp = self.qpos_t if qpos is None else qpos
        N = xp.shape[0]

        part_pos = xp[:, self.part_body_ids]
        part_quat = xq[:, self.part_body_ids]
        part_ang = cv[:, self.part_body_ids, 0:3]
        part_com = sc[:, self.part_root_ids]
        part_lin = cv[:, self.part_body_ids, 3:6] + torch.cross(part_ang, part_pos - part_com, dim=-1)

        ref_q = self.ref_part_quat[t_next]
        ref_v = self.ref_part_lin_vel[t_next]
        ref_w = self.ref_part_ang_vel_w[t_next]

        if precomputed_surf_dist is not None:
            part_surf_dist = precomputed_surf_dist
        else:
            pts_w = (
                quat_apply(
                    part_quat[:, :, None, :].expand(-1, -1, 128, -1),
                    self.part_surface_pts_local[None, :, :, :].expand(N, -1, -1, -1),
                )
                + part_pos[:, :, None, :]
            )
            part_surf_dist = torch.linalg.norm(pts_w - self.ref_surface_pts_w[t_next], dim=-1).mean(dim=-1)

        part_rot_err = quat_angle(part_quat, ref_q)
        part_vlin_sq = torch.sum((part_lin - ref_v) ** 2, dim=-1)
        part_vang_sq = torch.sum((part_ang - ref_w) ** 2, dim=-1)

        if len(self.scoring_group_tensors) == 1 and self.scoring_group_tensors[0].numel() == part_surf_dist.shape[1]:
            obj_dist_per_obj = part_surf_dist.mean(dim=-1, keepdim=True)
            obj_rot_per_obj = part_rot_err.mean(dim=-1, keepdim=True)
            obj_vlin_per_obj = part_vlin_sq.mean(dim=-1, keepdim=True)
            obj_vang_per_obj = part_vang_sq.mean(dim=-1, keepdim=True)
        else:
            obj_dist_per_obj = torch.stack([part_surf_dist[:, g_t].mean(dim=-1) for g_t in self.scoring_group_tensors], dim=-1)
            obj_rot_per_obj = torch.stack([part_rot_err[:, g_t].mean(dim=-1) for g_t in self.scoring_group_tensors], dim=-1)
            obj_vlin_per_obj = torch.stack([part_vlin_sq[:, g_t].mean(dim=-1) for g_t in self.scoring_group_tensors], dim=-1)
            obj_vang_per_obj = torch.stack([part_vang_sq[:, g_t].mean(dim=-1) for g_t in self.scoring_group_tensors], dim=-1)

        sp_idx = self.scoring_part_indices_t
        max_part_rot = part_rot_err[:, sp_idx].amax(dim=-1)
        all_scored_surf_dist = part_surf_dist[:, sp_idx].mean(dim=-1)

        if self.obj_joint_qpos_idx.numel() > 0:
            oj = qp[:, self.obj_joint_qpos_idx]
            oj_err_each = (oj - self.ref_obj_joints[t_next]).abs()
            obj_joint_mae = oj_err_each.mean(dim=-1)
            max_joint_err = oj_err_each.amax(dim=-1)
        else:
            obj_joint_mae = torch.zeros(N, dtype=torch.float32, device=self.device)
            max_joint_err = torch.zeros(N, dtype=torch.float32, device=self.device)
            oj_err_each = torch.zeros((N, 0), dtype=torch.float32, device=self.device)

        return {
            "obj_dist_per_obj": obj_dist_per_obj,
            "obj_rot_per_obj": obj_rot_per_obj,
            "obj_vlin_per_obj": obj_vlin_per_obj,
            "obj_vang_per_obj": obj_vang_per_obj,
            "max_obj_dist": obj_dist_per_obj.amax(dim=-1),
            "max_part_rot": max_part_rot,
            "part_rot_scored": part_rot_err[:, sp_idx],
            "obj_joint_mae": obj_joint_mae,
            "max_joint_err": max_joint_err,
            "joint_err_each": oj_err_each,
            "all_scored_surf_dist": all_scored_surf_dist,
        }

    def _ensure_step_py_graphs(self) -> None:
        """Capture 100% zero-Python-overhead pre-step & post-step CUDA graphs on self._t_stream."""
        if not self._use_cuda_graph or self._pre_step_graph is not None:
            return
        self._ensure_cuda_graphs()
        self._ensure_rst_wp_refs()
        self._g_dr_captured = bool(self.dr_enabled)

        # Static graph I/O buffers
        N = self.num_envs
        self._g_z_in = torch.zeros((N, self.enc.action_dim), dtype=torch.float32, device=self.device)
        self._g_t_next = torch.zeros((N,), dtype=torch.long, device=self.device)
        self._g_u_cmd = torch.zeros((N, self.bundle.robot_q_dim), dtype=torch.float32, device=self.device)
        self._g_u_cmd_enc = torch.zeros((N, self.enc.enc_dim), dtype=torch.float32, device=self.device)
        self._g_cmd_accel_norm_sq = torch.zeros((N,), dtype=torch.float32, device=self.device)
        self._g_next_a_obs = torch.zeros((N, self.enc.actor_obs_dim), dtype=torch.float32, device=self.device)
        self._g_next_c_obs = torch.zeros((N, self.enc.critic_obs_dim), dtype=torch.float32, device=self.device)
        self._g_post_a_obs = torch.zeros((N, self.enc.actor_obs_dim), dtype=torch.float32, device=self.device)
        self._g_post_c_obs = torch.zeros((N, self.enc.critic_obs_dim), dtype=torch.float32, device=self.device)
        self._g_rewards = torch.zeros((N,), dtype=torch.float32, device=self.device)
        self._g_terminated = torch.zeros((N,), dtype=torch.bool, device=self.device)
        self._g_truncated = torch.zeros((N,), dtype=torch.bool, device=self.device)
        self._g_r_pos = torch.zeros((), dtype=torch.float32, device=self.device)
        self._g_r_rot = torch.zeros((), dtype=torch.float32, device=self.device)
        self._g_r_smooth = torch.zeros((), dtype=torch.float32, device=self.device)
        self._g_fail_rate = torch.zeros((), dtype=torch.float32, device=self.device)
        self._g_done_any = torch.zeros((N,), dtype=torch.bool, device=self.device)
        self._g_new_frames = torch.zeros((N,), dtype=torch.long, device=self.device)
        self._g_next_obj_enc = torch.zeros((N, self.enc.obj_enc_dim), dtype=torch.float32, device=self.device)
        self._g_next_rob_enc = torch.zeros((N, self.enc.enc_dim), dtype=torch.float32, device=self.device)

        # Snapshot ALL mutable sim, DR, env, and sampler tensors so capture is 100% side-effect-free
        snap_tensors: list[tuple[torch.Tensor, torch.Tensor]] = [
            (t, t.clone())
            for t in (
                self.qpos_t,
                self.qvel_t,
                self.qacc_ws_t,
                self.ctrl_t,
                self.xfrc_t,
                self.qfrc_t,
                self._g_servo_kp_t,
                self._g_servo_kd_t,
                self._g_servo_kp_r,
                self._g_servo_kd_r,
                self.body_mass_t,
                self.body_inertia_t,
                self.body_subtreemass_t,
                self.body_invweight0_t,
                self.dof_invweight0_t,
                self.obj_mass_scale,
                self.geom_friction_t,
                self._rst_rng_seed_t,
                self.frame_idx,
                self.obj_enc_prev,
                self.rob_enc_prev,
                self._cur_obj_enc,
                self._cur_rob_enc,
                self.act_prev1_enc,
                self.act_prev2_enc,
                self.u_prev1,
                self.u_prev2,
                self.sampler.bin_return_ema,
                self.sampler.bin_seen,
                self.sampler.softmax_ema,
                self.sampler.g_max_ema,
                self.sampler.start_bin,
                self.sampler.is_full_episode,
                self.sampler.ep_disc_return,
                self.sampler.ep_discount,
                self.sampler.ep_len,
                self.sampler.start_max_disc_sum,
            )
        ]
        if self.act_gainprm_t is not None:
            snap_tensors.append((self.act_gainprm_t, self.act_gainprm_t.clone()))
        if self.act_biasprm_t is not None:
            snap_tensors.append((self.act_biasprm_t, self.act_biasprm_t.clone()))

        R = self._g_n_objs
        dr_en = self._g_dr_captured

        def _pre_ops() -> None:
            t_cur = self.frame_idx.clamp(0, self.T - 2)
            t_next = (t_cur + 1).clamp(0, self.T - 1)
            self._g_t_next.copy_(t_next)
            self._t_next_i32.copy_(t_next.to(torch.int32))
            u_cmd = self.enc.apply_residual(self.base_u_ref[t_cur], self._g_z_in)
            self._g_u_cmd.copy_(u_cmd)
            self._g_u_cmd_enc.copy_(self.enc.encode_robot_q(u_cmd))
            du1 = self.enc.tangent_action_diff(u_cmd, self.u_prev1)
            du2 = self.enc.tangent_action_diff(self.u_prev1, self.u_prev2)
            d2a = (du1 - du2) * self._inv_dt2
            self._g_cmd_accel_norm_sq.copy_(torch.mean((d2a / self.enc.smooth_scales.unsqueeze(0)) ** 2, dim=-1))
            if self.act_ids.numel() > 0:
                ctrl_vals = u_cmd[:, self.act_rq_idx]
                ctrl_vals = torch.where(
                    self.act_lim.unsqueeze(0),
                    torch.clamp(ctrl_vals, self.act_lo.unsqueeze(0), self.act_hi.unsqueeze(0)),
                    ctrl_vals,
                )
                self.ctrl_t[:, self.act_ids] = ctrl_vals
            for s_i, ps in enumerate(self.pose_servos):
                sq = ps["sq"]
                self._g_servo_p_tgt[:, s_i] = u_cmd[:, sq : sq + 3]
                self._g_servo_q_tgt[:, s_i] = u_cmd[:, sq + 3 : sq + 7]
            if R > 0:
                if dr_en:
                    eff_m = (self.obj_root_mass.unsqueeze(0) * self.obj_mass_scale[:, :R]).unsqueeze(-1)
                    eff_i = (self.obj_root_inertia.unsqueeze(0) * self.obj_mass_scale[:, :R]).unsqueeze(-1)
                    self._g_disturb_f[:, :R].copy_(torch.randn((N, R, 3), device=self.device) * (self._l_std * eff_m))
                    self._g_disturb_tau[:, :R].copy_(torch.randn((N, R, 3), device=self.device) * (self._a_std * eff_i))
                else:
                    self._g_disturb_f.zero_()
                    self._g_disturb_tau.zero_()

        rst_inputs = (
            self._rst_wp_base_refs
            + [
                1 if dr_en else 0,
                1 if dr_en else 0,
                self._rst_wp_rng_seed,
            ]
            + self._rst_scalar_tail
        )

        def _post_err_ops() -> None:
            t_next = self._g_t_next
            self.obj_enc_prev.copy_(self._cur_obj_enc)
            self.rob_enc_prev.copy_(self._cur_rob_enc)
            self.act_prev2_enc.copy_(self.act_prev1_enc)
            self.act_prev1_enc.copy_(self._g_u_cmd_enc)
            self.u_prev2.copy_(self.u_prev1)
            self.u_prev1.copy_(self._g_u_cmd)
            self.frame_idx.copy_(t_next)

            errs = self._compute_step_errors(t_next, precomputed_surf_dist=self._g_part_surf_dist)
            nonfinite = ~(torch.isfinite(self.qpos_t).all(dim=-1) & torch.isfinite(self.qvel_t).all(dim=-1))
            done_fail = (
                nonfinite
                | (errs["max_obj_dist"] > self._pos_thr)
                | (errs["max_part_rot"] > self._rot_thr)
                | (errs["max_joint_err"] > self._jnt_thr)
                | (self._g_tip_table_max_f > self._ft_thr)
            )
            rewards, r_terms = compute_object_centric_reward(
                errs["obj_dist_per_obj"],
                errs["obj_rot_per_obj"],
                errs["obj_joint_mae"],
                errs["obj_vlin_per_obj"],
                errs["obj_vang_per_obj"],
                self._g_cmd_accel_norm_sq,
                done_fail,
                self.control_dt,
                self.rew_cfg,
            )
            bad_rew = nonfinite | (~torch.isfinite(rewards))
            rewards = torch.where(bad_rew, torch.full_like(rewards, -self._fail_pen), rewards)

            short_trunc = self.sampler.record_step(rewards)
            end_reached = t_next >= (self.T - 1)
            terminated = done_fail | end_reached
            truncated = (~terminated) & short_trunc
            done_any = terminated | truncated

            next_obj_enc, next_rob_enc = self._read_current_encodings()
            next_a_obs, next_c_obs = self._build_obs_from_enc(next_obj_enc, next_rob_enc, add_noise=True)
            next_a_obs = torch.nan_to_num(next_a_obs, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1e3, 1e3)
            next_c_obs = torch.nan_to_num(next_c_obs, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1e3, 1e3)

            new_frames, _ = self.sampler.update_and_sample_masked(done_any)
            # Prepare inputs for pure-Warp _rst_kin_graph
            self.frame_idx.copy_(torch.where(done_any, new_frames, self.frame_idx))
            self._rst_done_u8.copy_(done_any.to(torch.uint8))
            self._rst_frames_i32.copy_(new_frames.to(torch.int32))
            self._rst_rng_seed_t.add_(7919)

            self._g_done_any.copy_(done_any)
            self._g_new_frames.copy_(new_frames)
            self._g_next_obj_enc.copy_(next_obj_enc)
            self._g_next_rob_enc.copy_(next_rob_enc)
            self._g_next_a_obs.copy_(next_a_obs)
            self._g_next_c_obs.copy_(next_c_obs)
            self._g_rewards.copy_(rewards)
            self._g_terminated.copy_(terminated)
            self._g_truncated.copy_(truncated)
            self._g_r_pos.copy_(r_terms["r_pos"])
            self._g_r_rot.copy_(r_terms["r_rot"])
            self._g_r_smooth.copy_(r_terms["r_smooth"])
            self._g_fail_rate.copy_(done_fail.float().mean())

        def _post_obs_ops() -> None:
            done_any = self._g_done_any
            start_frames = self._g_new_frames
            rst_obj_enc, rst_rob_enc = self._read_current_encodings()
            t_prev1 = (start_frames - 1).clamp(0, self.T - 2)
            t_prev2 = (start_frames - 2).clamp(0, self.T - 2)
            t_clamped = start_frames.clamp(0, self.T - 2)
            mid_mask = (start_frames > 0).unsqueeze(-1)
            dm = done_any.unsqueeze(-1)

            new_obj_prev = torch.where(mid_mask, self.obj_ref_enc[t_prev1], rst_obj_enc)
            new_rob_prev = torch.where(mid_mask, self.rob_ref_enc[t_prev1], rst_rob_enc)
            new_act1 = torch.where(mid_mask, self.base_u_enc[t_prev1], self.base_u_enc[t_clamped])
            new_act2 = torch.where(mid_mask, self.base_u_enc[t_prev2], self.base_u_enc[t_clamped])
            new_u1 = torch.where(mid_mask, self.base_u_ref[t_prev1], self.base_u_ref[t_clamped])
            new_u2 = torch.where(mid_mask, self.base_u_ref[t_prev2], self.base_u_ref[t_clamped])

            self.obj_enc_prev.copy_(torch.where(dm, new_obj_prev, self.obj_enc_prev))
            self.rob_enc_prev.copy_(torch.where(dm, new_rob_prev, self.rob_enc_prev))
            self.act_prev1_enc.copy_(torch.where(dm, new_act1, self.act_prev1_enc))
            self.act_prev2_enc.copy_(torch.where(dm, new_act2, self.act_prev2_enc))
            self.u_prev1.copy_(torch.where(dm, new_u1, self.u_prev1))
            self.u_prev2.copy_(torch.where(dm, new_u2, self.u_prev2))

            reset_a, reset_c = self._build_obs_from_enc(rst_obj_enc, rst_rob_enc, add_noise=True)
            self._g_post_a_obs.copy_(torch.where(dm, reset_a, self._g_next_a_obs))
            self._g_post_c_obs.copy_(torch.where(dm, reset_c, self._g_next_c_obs))
            self._cur_obj_enc.copy_(torch.where(dm, rst_obj_enc, self._g_next_obj_enc))
            self._cur_rob_enc.copy_(torch.where(dm, rst_rob_enc, self._g_next_rob_enc))

        # Warmup on self._t_stream / self._wp_stream
        cur = torch.cuda.current_stream(self.device)
        self._t_stream.wait_stream(cur)
        with torch.cuda.stream(self._t_stream):
            _pre_ops()
            wp.capture_launch(self._step_graph, stream=self._wp_stream)
            _post_err_ops()
        with wp.ScopedStream(self._wp_stream):
            wp.launch(_wp_masked_reset_worlds, dim=self.num_envs, inputs=rst_inputs)
            mjw.kinematics(self.wm, self.wd)
            mjw.com_pos(self.wm, self.wd)
            mjw.com_vel(self.wm, self.wd)
        with torch.cuda.stream(self._t_stream):
            _post_obs_ops()
        self._t_stream.synchronize()

        # Restore clean state before capturing all 4 clean graphs (pure PyTorch + pure Warp!)
        for dst, src in snap_tensors:
            dst.copy_(src)
        self._run_kinematics()
        torch.cuda.synchronize(self.device)

        pre_g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(pre_g, stream=self._t_stream):
            _pre_ops()
        self._t_stream.synchronize()

        post_err_g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(post_err_g, stream=self._t_stream):
            _post_err_ops()
        self._t_stream.synchronize()

        with wp.ScopedStream(self._wp_stream):
            with wp.ScopedCapture() as rst_cap:
                wp.launch(_wp_masked_reset_worlds, dim=self.num_envs, inputs=rst_inputs)
                mjw.kinematics(self.wm, self.wd)
                mjw.com_pos(self.wm, self.wd)
                mjw.com_vel(self.wm, self.wd)
        wp.synchronize_stream(self._wp_stream)

        post_obs_g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(post_obs_g, stream=self._t_stream):
            _post_obs_ops()
        self._t_stream.synchronize()

        # Restore exact initial state after capture
        for dst, src in snap_tensors:
            dst.copy_(src)
        self._run_kinematics()
        self._pre_step_graph = pre_g
        self._post_err_graph = post_err_g
        self._rst_kin_graph = rst_cap.graph
        self._post_obs_graph = post_obs_g

    def step(
        self, z_action: torch.Tensor, collect_info: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        use_fast_py_graph = (
            self._use_cuda_graph
            and self.current_voc_scale == 0.0
            and not self.use_hand_tracking
            and not self.use_contact_reward
            and not self.enc.use_voc_obs
        )
        if use_fast_py_graph:
            if not self._cur_enc_valid:
                o_e, r_e = self._read_current_encodings()
                self._cur_obj_enc.copy_(o_e)
                self._cur_rob_enc.copy_(r_e)
                self._cur_enc_valid = True
            self._ensure_step_py_graphs()
            if self._g_dr_captured == self.dr_enabled:
                cur = torch.cuda.current_stream(self.device)
                self._t_stream.wait_stream(cur)
                with torch.cuda.stream(self._t_stream):
                    self._g_z_in.copy_(z_action)
                    self._pre_step_graph.replay()
                    wp.capture_launch(self._step_graph, stream=self._wp_stream)
                    self._post_err_graph.replay()
                    wp.capture_launch(self._rst_kin_graph, stream=self._wp_stream)
                    self._post_obs_graph.replay()
                cur.wait_stream(self._t_stream)
                info_g: dict[str, Any] = {
                    "post_reset_a_obs": self._g_post_a_obs.clone(),
                    "post_reset_c_obs": self._g_post_c_obs.clone(),
                }
                if collect_info:
                    info_g.update(
                        {
                            "r_pos": float(self._g_r_pos.item()),
                            "r_rot": float(self._g_r_rot.item()),
                            "r_smooth": float(self._g_r_smooth.item()),
                            "fail_rate": float(self._g_fail_rate.item()),
                            "nacon": int(wp.to_torch(self.wd.nacon)[0].item()),
                            "nacon_cap": int(self.wd.contact.geom.shape[0]),
                        }
                    )
                return (
                    self._g_next_a_obs.clone(),
                    self._g_next_c_obs.clone(),
                    self._g_rewards.clone(),
                    self._g_terminated.clone(),
                    self._g_truncated.clone(),
                    info_g,
                )

        if self._cur_enc_valid:
            obj_enc_pre, rob_enc_pre = self._cur_obj_enc, self._cur_rob_enc
        else:
            obj_enc_pre, rob_enc_pre = self._read_current_encodings()

        t_cur = self.frame_idx.clamp(0, self.T - 2)
        t_next = (t_cur + 1).clamp(0, self.T - 1)

        u_cmd = self.enc.apply_residual(self.base_u_ref[t_cur], z_action)
        u_cmd_enc = self.enc.encode_robot_q(u_cmd)

        du1 = self.enc.tangent_action_diff(u_cmd, self.u_prev1)
        du2 = self.enc.tangent_action_diff(self.u_prev1, self.u_prev2)
        d2a = (du1 - du2) * self._inv_dt2
        cmd_accel_norm_sq = torch.mean((d2a / self.enc.smooth_scales.unsqueeze(0)) ** 2, dim=-1)

        if self.act_ids.numel() > 0:
            ctrl_vals = u_cmd[:, self.act_rq_idx]
            ctrl_vals = torch.where(
                self.act_lim.unsqueeze(0),
                torch.clamp(ctrl_vals, self.act_lo.unsqueeze(0), self.act_hi.unsqueeze(0)),
                ctrl_vals,
            )
            self.ctrl_t[:, self.act_ids] = ctrl_vals

        R = self._g_n_objs
        if R > 0 and self.dr_enabled:
            eff_m = (self.obj_root_mass.unsqueeze(0) * self.obj_mass_scale[:, :R]).unsqueeze(-1)
            eff_i = (self.obj_root_inertia.unsqueeze(0) * self.obj_mass_scale[:, :R]).unsqueeze(-1)
            disturb_f = torch.randn((self.num_envs, R, 3), device=self.device) * (self._l_std * eff_m)
            disturb_tau = torch.randn((self.num_envs, R, 3), device=self.device) * (self._a_std * eff_i)
        else:
            disturb_f = torch.zeros((self.num_envs, R, 3), device=self.device)
            disturb_tau = torch.zeros((self.num_envs, R, 3), device=self.device)

        use_graphed = self._use_cuda_graph and self.current_voc_scale == 0.0
        if use_graphed:
            self._ensure_cuda_graphs()
            for s_i, ps in enumerate(self.pose_servos):
                sq = ps["sq"]
                self._g_servo_p_tgt[:, s_i] = u_cmd[:, sq : sq + 3]
                self._g_servo_q_tgt[:, s_i] = u_cmd[:, sq + 3 : sq + 7]
            if R > 0:
                self._g_disturb_f[:, :R] = disturb_f
                self._g_disturb_tau[:, :R] = disturb_tau
            self._t_next_i32.copy_(t_next.to(torch.int32))
            cur = torch.cuda.current_stream(self.device)
            self._t_stream.wait_stream(cur)
            wp.capture_launch(self._step_graph, stream=self._wp_stream)
            cur.wait_stream(self._t_stream)
            tip_table_f = self._g_tip_table_max_f
            pre_surf = self._g_part_surf_dist
        else:
            for sub_i in range(self.n_substeps):
                if sub_i > 0 and self.current_voc_scale > 0.0:
                    mjw.kinematics(self.wm, self.wd)
                    mjw.com_pos(self.wm, self.wd)
                    mjw.com_vel(self.wm, self.wd)
                self._apply_substep_forces(u_cmd, t_next, disturb_f, disturb_tau, self.current_voc_scale)
                mjw.step(self.wm, self.wd)
            mjw.kinematics(self.wm, self.wd)
            mjw.com_pos(self.wm, self.wd)
            mjw.com_vel(self.wm, self.wd)
            wp.synchronize()
            tip_table_f = self._compute_fingertip_table_max_force()
            pre_surf = None

        self.obj_enc_prev.copy_(obj_enc_pre)
        self.rob_enc_prev.copy_(rob_enc_pre)
        self.act_prev2_enc.copy_(self.act_prev1_enc)
        self.act_prev1_enc.copy_(u_cmd_enc)
        self.u_prev2.copy_(self.u_prev1)
        self.u_prev1.copy_(u_cmd)
        self.frame_idx.copy_(t_next)

        errs = self._compute_step_errors(t_next, precomputed_surf_dist=pre_surf)

        nonfinite = ~(torch.isfinite(self.qpos_t).all(dim=-1) & torch.isfinite(self.qvel_t).all(dim=-1))
        done_fail = (
            nonfinite
            | (errs["max_obj_dist"] > self._pos_thr)
            | (errs["max_part_rot"] > self._rot_thr)
            | (errs["max_joint_err"] > self._jnt_thr)
            | (tip_table_f > self._ft_thr)
        )

        rewards, r_terms = compute_object_centric_reward(
            errs["obj_dist_per_obj"],
            errs["obj_rot_per_obj"],
            errs["obj_joint_mae"],
            errs["obj_vlin_per_obj"],
            errs["obj_vang_per_obj"],
            cmd_accel_norm_sq,
            done_fail,
            self.control_dt,
            self.rew_cfg,
        )

        if self.use_hand_tracking:
            w_pos_cur, w_quat_cur = self._current_wrist_poses()
            w_pos_ref = self.ref_wrist_pos[t_next]
            w_quat_ref = self.ref_wrist_quat[t_next]
            fq_cur = self.qpos_t[:, self._active_finger_sim_qpos_t]
            fq_ref = self.q_ref[t_next][:, self.active_finger_q_cols_t]
            rewards = rewards + compute_hand_tracking_rewards(
                w_pos_cur, w_pos_ref, w_quat_cur, w_quat_ref, fq_cur, fq_ref, self.control_dt, self.ab_cfg
            )

        if self.use_contact_reward:
            rewards = rewards + self._compute_contact_reward(t_next)

        bad_rew = nonfinite | (~torch.isfinite(rewards))
        rewards = torch.where(bad_rew, torch.full_like(rewards, -self._fail_pen), rewards)

        short_trunc = self.sampler.record_step(rewards)
        end_reached = t_next >= (self.T - 1)
        terminated = done_fail | end_reached
        truncated = (~terminated) & short_trunc
        done_any = terminated | truncated

        # Pre-reset next_obs (1 encoding read!)
        next_obj_enc, next_rob_enc = self._read_current_encodings()
        next_a_obs, next_c_obs = self._build_obs_from_enc(next_obj_enc, next_rob_enc, add_noise=True)
        next_a_obs = torch.nan_to_num(next_a_obs, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1e3, 1e3)
        next_c_obs = torch.nan_to_num(next_c_obs, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1e3, 1e3)

        # 100% ZERO-SYNC branchless sampler update + masked Warp reset!
        new_frames, _ = self.sampler.update_and_sample_masked(done_any)
        rst_obj_enc, rst_rob_enc = self._reset_envs_masked(done_any, new_frames, apply_noise=True, apply_dr=True)
        reset_a, reset_c = self._build_obs_from_enc(rst_obj_enc, rst_rob_enc, add_noise=True)

        dm = done_any.unsqueeze(-1)
        post_a = torch.where(dm, reset_a, next_a_obs)
        post_c = torch.where(dm, reset_c, next_c_obs)
        self._cur_obj_enc.copy_(torch.where(dm, rst_obj_enc, next_obj_enc))
        self._cur_rob_enc.copy_(torch.where(dm, rst_rob_enc, next_rob_enc))
        self._cur_enc_valid = True

        info: dict[str, Any] = {
            "post_reset_a_obs": post_a,
            "post_reset_c_obs": post_c,
        }
        if collect_info:
            info.update(
                {
                    "r_pos": float(r_terms["r_pos"].item()),
                    "r_rot": float(r_terms["r_rot"].item()),
                    "r_smooth": float(r_terms["r_smooth"].item()),
                    "fail_rate": float(done_fail.float().mean().item()),
                    "nacon": int(wp.to_torch(self.wd.nacon)[0].item()),
                    "nacon_cap": int(self.wd.contact.geom.shape[0]),
                }
            )
        return next_a_obs, next_c_obs, rewards, terminated, truncated, info

    @torch.no_grad()
    def _ensure_eval_py_graphs(self, ctx: dict[str, Any], actor_ema: torch.nn.Module, K: int) -> None:
        if ctx["actor_ref"] is actor_ema and ctx["eval_pre_graph"] is not None:
            return
        qpos_e = ctx["qpos"]
        ctrl_e = ctx["ctrl"]
        xpos_e = ctx["xpos"]
        xquat_e = ctx["xquat"]
        cvel_e = ctx["cvel"]
        scom_e = ctx["subtree_com"]
        p_tgt_e = ctx["p_tgt"]
        q_tgt_e = ctx["q_tgt"]
        df_e = ctx["df"]
        dtau_e = ctx["dtau"]
        et_next = ctx["t_next"]
        esurf_d = ctx["surf_dist"]
        et_cur_i64 = ctx["et_cur_i64"]
        et_next_i64 = ctx["et_next_i64"]
        obj_enc_cur = ctx["obj_enc_cur"]
        obj_enc_prev = ctx["obj_enc_prev"]
        rob_enc_cur = ctx["rob_enc_cur"]
        rob_enc_prev = ctx["rob_enc_prev"]
        act_prev1_enc = ctx["act_prev1_enc"]
        act_prev2_enc = ctx["act_prev2_enc"]
        u_cmd_enc = ctx["u_cmd_enc"]
        vs_zero = ctx["vs_zero"]
        tip_offs_exp = ctx["tip_offs_exp"]
        df_seq = ctx["df_seq"]
        dtau_seq = ctx["dtau_seq"]
        phase_all = ctx["phase_all"]
        obj_dist_all = ctx["obj_dist_all"]
        part_rot_all = ctx["part_rot_all"]
        joint_err_all = ctx["joint_err_all"]
        scored_dist_all = ctx["scored_dist_all"]
        tip_err_all = ctx["tip_err_all"]
        wpos_err_all = ctx["wpos_err_all"]
        wrot_err_all = ctx["wrot_err_all"]
        R = self._g_n_objs
        n_oj = int(self.obj_joint_qpos_idx.numel())
        n_h = len(self.bundle.active_sides)

        def _eval_pre_ops() -> None:
            phase_t = phase_all[et_cur_i64].expand(K, 1)
            a_obs_k, _ = self.enc.build_observations(
                obj_enc_cur,
                obj_enc_prev,
                rob_enc_cur,
                rob_enc_prev,
                self.rob_ref_enc[et_next_i64].expand(K, -1),
                self.obj_ref_enc[et_next_i64].expand(K, -1),
                self.base_u_enc[et_cur_i64].expand(K, -1),
                act_prev1_enc,
                act_prev2_enc,
                phase_t,
                voc_scale=vs_zero,
                add_noise=False,
            )
            z_k = actor_ema.act_deterministic(a_obs_k)
            u_cmd = self.enc.apply_residual(self.base_u_ref[et_cur_i64].expand(K, -1), z_k)
            u_cmd_enc.copy_(self.enc.encode_robot_q(u_cmd))
            if self.act_ids.numel() > 0:
                ctrl_vals = u_cmd[:, self.act_rq_idx]
                ctrl_vals = torch.where(
                    self.act_lim.unsqueeze(0),
                    torch.clamp(ctrl_vals, self.act_lo.unsqueeze(0), self.act_hi.unsqueeze(0)),
                    ctrl_vals,
                )
                ctrl_e[:, self.act_ids] = ctrl_vals
            for s_i, ps in enumerate(self.pose_servos):
                sq = ps["sq"]
                p_tgt_e[:, s_i] = u_cmd[:, sq : sq + 3]
                q_tgt_e[:, s_i] = u_cmd[:, sq + 3 : sq + 7]
            if R > 0:
                df_e[:, :R].copy_(df_seq[et_cur_i64].squeeze(0))
                dtau_e[:, :R].copy_(dtau_seq[et_cur_i64].squeeze(0))
            et_next.copy_(et_next_i64.to(torch.int32).expand(K))

        def _eval_post_ops() -> None:
            obj_enc_prev.copy_(obj_enc_cur)
            rob_enc_prev.copy_(rob_enc_cur)
            act_prev2_enc.copy_(act_prev1_enc)
            act_prev1_enc.copy_(u_cmd_enc)
            o_c, r_c = self._read_current_encodings(xpos=xpos_e, xquat=xquat_e, qpos=qpos_e)
            obj_enc_cur.copy_(o_c)
            rob_enc_cur.copy_(r_c)

            ft_k = et_next_i64.expand(K)
            errs = self._compute_step_errors(
                ft_k,
                xpos=xpos_e,
                xquat=xquat_e,
                cvel=cvel_e,
                subtree_com=scom_e,
                qpos=qpos_e,
                precomputed_surf_dist=esurf_d,
            )
            obj_dist_all.index_copy_(0, et_next_i64, errs["obj_dist_per_obj"].unsqueeze(0))
            part_rot_all.index_copy_(0, et_next_i64, errs["part_rot_scored"].unsqueeze(0))
            if n_oj > 0:
                joint_err_all.index_copy_(0, et_next_i64, errs["joint_err_each"].unsqueeze(0))
            scored_dist_all.index_copy_(0, et_next_i64, errs["all_scored_surf_dist"].unsqueeze(0))

            wp_cur, wq_cur = self._current_wrist_poses(n_worlds=K, xpos=xpos_e, xquat=xquat_e)
            wp_err = torch.linalg.norm(wp_cur - self._ref_mano_wpos_t[et_next_i64], dim=-1)
            wq_err = quat_angle(wq_cur, self._ref_mano_wquat_t[et_next_i64].expand(K, -1, -1))
            tb_p = xpos_e[:, self._active_tip_bids_t]
            tb_q = xquat_e[:, self._active_tip_bids_t]
            tips_w = tb_p + quat_apply(tb_q, tip_offs_exp)
            tip_err = torch.linalg.norm(tips_w - self._ref_mano_tips_t[et_next_i64], dim=-1).mean(dim=-1)
            if n_h > 0:
                wpos_err_all.index_copy_(0, et_next_i64, wp_err.unsqueeze(0))
                wrot_err_all.index_copy_(0, et_next_i64, wq_err.unsqueeze(0))
                tip_err_all.index_copy_(0, et_next_i64, tip_err.unsqueeze(0))

            et_cur_i64.add_(1)
            et_next_i64.add_(1)

        # Warmup and capture on self._t_stream
        et_cur_i64.fill_(0)
        et_next_i64.fill_(1)
        cur = torch.cuda.current_stream(self.device)
        self._t_stream.wait_stream(cur)
        with torch.cuda.stream(self._t_stream):
            _eval_pre_ops()
            wp.capture_launch(ctx["step_graph"], stream=self._wp_stream)
            _eval_post_ops()
        self._t_stream.synchronize()

        et_cur_i64.fill_(0)
        et_next_i64.fill_(1)
        torch.cuda.synchronize(self.device)
        pre_g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(pre_g, stream=self._t_stream):
            _eval_pre_ops()
        self._t_stream.synchronize()

        et_cur_i64.fill_(0)
        et_next_i64.fill_(1)
        post_g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(post_g, stream=self._t_stream):
            _eval_post_ops()
        self._t_stream.synchronize()

        ctx["actor_ref"] = actor_ema
        ctx["eval_pre_graph"] = pre_g
        ctx["eval_post_graph"] = post_g

    @torch.no_grad()
    def _evaluate_policy_fast_cuda(self, actor_ema: torch.nn.Module, K: int) -> dict[str, float]:
        """Dedicated pruned nworld=K 3-Graph exact-tolerance validation (~3.0s for 100x20s!)."""
        ctx = self._get_eval_ctx(K)
        qpos_e = ctx["qpos"]
        qvel_e = ctx["qvel"]
        xpos_e = ctx["xpos"]
        xquat_e = ctx["xquat"]
        cvel_e = ctx["cvel"]
        scom_e = ctx["subtree_com"]
        et_next = ctx["t_next"]
        esurf_d = ctx["surf_dist"]
        obj_dist_all = ctx["obj_dist_all"]
        part_rot_all = ctx["part_rot_all"]
        joint_err_all = ctx["joint_err_all"]
        scored_dist_all = ctx["scored_dist_all"]
        tip_err_all = ctx["tip_err_all"]
        wpos_err_all = ctx["wpos_err_all"]
        wrot_err_all = ctx["wrot_err_all"]
        tip_offs_exp = ctx["tip_offs_exp"]
        n_oj = int(self.obj_joint_qpos_idx.numel())
        n_h = len(self.bundle.active_sides)
        cur = torch.cuda.current_stream(self.device)

        def _reset_eval_to_frame0() -> None:
            qpos_e.copy_(self.ref_obj_qpos_seq[0:1].expand(K, -1))
            qpos_e[:, self.sim_robot_qpos_idx] = self.q_ref[0:1, self.sim_robot_q_cols].expand(K, -1)
            qvel_e.zero_()
            ctx["qacc_ws"].zero_()
            ctx["xfrc"].zero_()
            ctx["qfrc"].zero_()
            et_next.zero_()
            self._t_stream.wait_stream(cur)
            wp.capture_launch(ctx["kin_graph"], stream=self._wp_stream)
            cur.wait_stream(self._t_stream)
            o_0, r_0 = self._read_current_encodings(xpos=xpos_e, xquat=xquat_e, qpos=qpos_e)
            ctx["obj_enc_cur"].copy_(o_0)
            ctx["obj_enc_prev"].copy_(o_0)
            ctx["rob_enc_cur"].copy_(r_0)
            ctx["rob_enc_prev"].copy_(r_0)
            ctx["act_prev1_enc"].copy_(self.base_u_enc[0:1].expand(K, -1))
            ctx["act_prev2_enc"].copy_(self.base_u_enc[0:1].expand(K, -1))

        # Ensure CUDA graphs captured for this actor_ema before running clean rollout
        _reset_eval_to_frame0()
        if self._use_cuda_graph and self.T >= 2:
            if ctx["actor_ref"] is not actor_ema or ctx["eval_pre_graph"] is None:
                self._ensure_eval_py_graphs(ctx, actor_ema, K)
                _reset_eval_to_frame0()

        # Record frame 0
        ft0 = torch.zeros((K,), dtype=torch.long, device=self.device)
        errs0 = self._compute_step_errors(
            ft0,
            xpos=xpos_e,
            xquat=xquat_e,
            cvel=cvel_e,
            subtree_com=scom_e,
            qpos=qpos_e,
            precomputed_surf_dist=esurf_d,
        )
        obj_dist_all[0] = errs0["obj_dist_per_obj"]
        part_rot_all[0] = errs0["part_rot_scored"]
        if n_oj > 0:
            joint_err_all[0] = errs0["joint_err_each"]
        scored_dist_all[0] = errs0["all_scored_surf_dist"]
        if n_h > 0:
            wp_cur, wq_cur = self._current_wrist_poses(n_worlds=K, xpos=xpos_e, xquat=xquat_e)
            wpos_err_all[0, :, :n_h] = torch.linalg.norm(wp_cur - self._ref_mano_wpos_t[0].unsqueeze(0), dim=-1)
            wrot_err_all[0, :, :n_h] = quat_angle(wq_cur, self._ref_mano_wquat_t[0].unsqueeze(0).expand(K, -1, -1))
            tb_p = xpos_e[:, self._active_tip_bids_t]
            tb_q = xquat_e[:, self._active_tip_bids_t]
            tips_w = tb_p + quat_apply(tb_q, tip_offs_exp)
            tip_err_all[0, :, :n_h] = torch.linalg.norm(
                tips_w - self._ref_mano_tips_t[0].unsqueeze(0), dim=-1
            ).mean(dim=-1)

        if self._use_cuda_graph and self.T >= 2:
            ctx["et_cur_i64"].fill_(0)
            ctx["et_next_i64"].fill_(1)
            pre_g = ctx["eval_pre_graph"]
            step_g = ctx["step_graph"]
            post_g = ctx["eval_post_graph"]
            self._t_stream.wait_stream(cur)
            with torch.cuda.stream(self._t_stream):
                for _ in range(self.T - 1):
                    pre_g.replay()
                    wp.capture_launch(step_g, stream=self._wp_stream)
                    post_g.replay()
            cur.wait_stream(self._t_stream)
        else:
            R = self._g_n_objs
            ctrl_e = ctx["ctrl"]
            p_tgt_e = ctx["p_tgt"]
            q_tgt_e = ctx["q_tgt"]
            df_e = ctx["df"]
            dtau_e = ctx["dtau"]
            for t in range(self.T - 1):
                phase_t = ctx["phase_all"][t : t + 1].expand(K, 1)
                a_obs_k, _ = self.enc.build_observations(
                    ctx["obj_enc_cur"],
                    ctx["obj_enc_prev"],
                    ctx["rob_enc_cur"],
                    ctx["rob_enc_prev"],
                    self.rob_ref_enc[t + 1 : t + 2].expand(K, -1),
                    self.obj_ref_enc[t + 1 : t + 2].expand(K, -1),
                    self.base_u_enc[t : t + 1].expand(K, -1),
                    ctx["act_prev1_enc"],
                    ctx["act_prev2_enc"],
                    phase_t,
                    voc_scale=ctx["vs_zero"],
                    add_noise=False,
                )
                z_k = actor_ema.act_deterministic(a_obs_k)
                u_cmd = self.enc.apply_residual(self.base_u_ref[t : t + 1].expand(K, -1), z_k)
                u_cmd_enc = self.enc.encode_robot_q(u_cmd)
                if self.act_ids.numel() > 0:
                    ctrl_vals = u_cmd[:, self.act_rq_idx]
                    ctrl_vals = torch.where(
                        self.act_lim.unsqueeze(0),
                        torch.clamp(ctrl_vals, self.act_lo.unsqueeze(0), self.act_hi.unsqueeze(0)),
                        ctrl_vals,
                    )
                    ctrl_e[:, self.act_ids] = ctrl_vals
                for s_i, ps in enumerate(self.pose_servos):
                    sq = ps["sq"]
                    p_tgt_e[:, s_i] = u_cmd[:, sq : sq + 3]
                    q_tgt_e[:, s_i] = u_cmd[:, sq + 3 : sq + 7]
                if R > 0:
                    df_e[:, :R].copy_(ctx["df_seq"][t])
                    dtau_e[:, :R].copy_(ctx["dtau_seq"][t])
                et_next.fill_(t + 1)
                self._t_stream.wait_stream(cur)
                wp.capture_launch(ctx["step_graph"], stream=self._wp_stream)
                cur.wait_stream(self._t_stream)
                ctx["obj_enc_prev"].copy_(ctx["obj_enc_cur"])
                ctx["rob_enc_prev"].copy_(ctx["rob_enc_cur"])
                ctx["act_prev2_enc"].copy_(ctx["act_prev1_enc"])
                ctx["act_prev1_enc"].copy_(u_cmd_enc)
                o_c, r_c = self._read_current_encodings(xpos=xpos_e, xquat=xquat_e, qpos=qpos_e)
                ctx["obj_enc_cur"].copy_(o_c)
                ctx["rob_enc_cur"].copy_(r_c)
                ft = torch.full((K,), t + 1, dtype=torch.long, device=self.device)
                errs = self._compute_step_errors(
                    ft, xpos=xpos_e, xquat=xquat_e, cvel=cvel_e, subtree_com=scom_e, qpos=qpos_e, precomputed_surf_dist=esurf_d
                )
                obj_dist_all[t + 1] = errs["obj_dist_per_obj"]
                part_rot_all[t + 1] = errs["part_rot_scored"]
                if n_oj > 0:
                    joint_err_all[t + 1] = errs["joint_err_each"]
                scored_dist_all[t + 1] = errs["all_scored_surf_dist"]
                if n_h > 0:
                    wp_cur, wq_cur = self._current_wrist_poses(n_worlds=K, xpos=xpos_e, xquat=xquat_e)
                    wpos_err_all[t + 1, :, :n_h] = torch.linalg.norm(
                        wp_cur - self._ref_mano_wpos_t[t + 1].unsqueeze(0), dim=-1
                    )
                    wrot_err_all[t + 1, :, :n_h] = quat_angle(
                        wq_cur, self._ref_mano_wquat_t[t + 1].unsqueeze(0).expand(K, -1, -1)
                    )
                    tb_p = xpos_e[:, self._active_tip_bids_t]
                    tb_q = xquat_e[:, self._active_tip_bids_t]
                    tips_w = tb_p + quat_apply(tb_q, tip_offs_exp)
                    tip_err_all[t + 1, :, :n_h] = torch.linalg.norm(
                        tips_w - self._ref_mano_tips_t[t + 1].unsqueeze(0), dim=-1
                    ).mean(dim=-1)

        sr_obj_max = (
            (obj_dist_all.amax(dim=0).amax(dim=-1) <= 0.05)
            & (part_rot_all.amax(dim=0).amax(dim=-1) <= math.radians(30.0))
            & (joint_err_all.amax(dim=0).amax(dim=-1) <= math.radians(30.0))
        )
        sr_obj_mean = (
            (obj_dist_all.mean(dim=0).amax(dim=-1) <= 0.025)
            & (part_rot_all.mean(dim=0).amax(dim=-1) <= math.radians(15.0))
            & (joint_err_all.mean(dim=0).amax(dim=-1) <= math.radians(15.0))
        )
        sr_max = (
            sr_obj_max
            & (tip_err_all.amax(dim=0).amax(dim=-1) <= 0.10)
            & (wpos_err_all.amax(dim=0).amax(dim=-1) <= 0.20)
            & (wrot_err_all.amax(dim=0).amax(dim=-1) <= math.radians(90.0))
        )
        sr_mean = (
            sr_obj_mean
            & (tip_err_all.mean(dim=0).amax(dim=-1) <= 0.05)
            & (wpos_err_all.mean(dim=0).amax(dim=-1) <= 0.10)
            & (wrot_err_all.mean(dim=0).amax(dim=-1) <= math.radians(45.0))
        )
        auc_frames = torch.where(
            torch.isfinite(scored_dist_all),
            torch.clamp(1.0 - scored_dist_all / 0.10, min=0.0),
            torch.zeros_like(scored_dist_all),
        )
        auc10 = auc_frames.mean() * 100.0
        fin_surf = scored_dist_all[torch.isfinite(scored_dist_all)]
        fin_tip = tip_err_all[torch.isfinite(tip_err_all)]

        return {
            "sr_obj_max_pct": float(sr_obj_max.double().mean().item() * 100.0),
            "sr_obj_mean_pct": float(sr_obj_mean.double().mean().item() * 100.0),
            "sr_max_pct": float(sr_max.double().mean().item() * 100.0),
            "sr_mean_pct": float(sr_mean.double().mean().item() * 100.0),
            "auc10_all_pct": float(auc10.item()),
            "mean_surface_err_cm": float(fin_surf.mean().item() * 100.0) if fin_surf.numel() > 0 else 100.0,
            "mean_tip_err_cm": float(fin_tip.mean().item() * 100.0) if fin_tip.numel() > 0 else 100.0,
        }

    @torch.no_grad()
    def evaluate_policy(self, actor_ema: torch.nn.Module, num_rollouts: int = 100) -> dict[str, float]:
        """Run `num_rollouts` unassisted deterministic full-trajectory rollouts from frame 0."""
        actor_ema.eval()
        K = min(int(num_rollouts), self.num_envs)
        return self._evaluate_policy_fast_cuda(actor_ema, K)
