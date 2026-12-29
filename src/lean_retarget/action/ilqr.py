"""Whole-trajectory box-constrained iLQR (Tassa et al. 2014) block-wise per hand (Appendix B).

Solves Eq. (7):
    min_{u_{1:T-1}} sum_t h * l_track(x_{t+1}, x_ref_{t+1}) + (lambda_a * h / d_u) * sum_{t>=3} ||S^-1 Delta^2 u_t||^2
    s.t. x_1 = x_ref_1, x_{t+1} = F_h(x_t, u_t), u_min <= u_t <= u_max

Key design details:
- Block-wise per hand (preserves coupling between fingers and arm/wrist of each hand).
- Augmented state [q_h, v_h, u_{t-1}, u_{t-2}] so Delta^2 u_t is handled EXACTLY in Riccati!
- Control-limited projected-Newton box QP at every step of the backward pass.
- Nonlinear forward line search accepting only strict cost reductions.
- Fork-based ProcessPoolExecutor for true multi-core finite-difference linearization.
"""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import mujoco
import numpy as np

from lean_retarget.action.servo_dynamics import step_control_interval
from lean_retarget.math_utils import (
    np_quat_conj,
    np_quat_mul,
    np_quat_normalize,
    np_quat_to_rotvec,
    np_rotvec_to_quat,
)
from lean_retarget.task_io import TaskBundle

_LIN_CTX: dict[str, Any] = {}


def _solve_box_qp(
    H: np.ndarray,
    g: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    x0: np.ndarray | None = None,
    max_iters: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Tassa et al. (2014) Projected-Newton box-constrained QP solver.

        min_x  0.5 x^T H x + g^T x   s.t.  lb <= x <= ub
    """
    n = H.shape[0]
    if x0 is None:
        x = np.clip(np.zeros(n, dtype=np.float64), lb, ub)
    else:
        x = np.clip(x0.copy(), lb, ub)

    H_sym = 0.5 * (H + H.T)
    for _ in range(max_iters):
        grad = H_sym @ x + g
        clamped_lo = (x <= lb + 1e-12) & (grad > 0.0)
        clamped_hi = (x >= ub - 1e-12) & (grad < 0.0)
        clamped = clamped_lo | clamped_hi
        free = ~clamped
        if not np.any(free):
            break
        H_ff = H_sym[np.ix_(free, free)]
        g_f = grad[free]
        try:
            L = np.linalg.cholesky(H_ff + 1e-9 * np.eye(H_ff.shape[0]))
            dx_f = -np.linalg.solve(L.T, np.linalg.solve(L, g_f))
        except np.linalg.LinAlgError:
            dx_f = -np.linalg.lstsq(H_ff + 1e-6 * np.eye(H_ff.shape[0]), g_f, rcond=None)[0]
        if np.linalg.norm(dx_f) < 1e-10:
            break
        dx = np.zeros(n, dtype=np.float64)
        dx[free] = dx_f
        val_cur = 0.5 * float(x @ H_sym @ x) + float(g @ x)
        alpha = 1.0
        improved = False
        while alpha > 1e-4:
            x_try = np.clip(x + alpha * dx, lb, ub)
            val_try = 0.5 * float(x_try @ H_sym @ x_try) + float(g @ x_try)
            if val_try < val_cur - 1e-12:
                x = x_try
                improved = True
                break
            alpha *= 0.5
        if not improved:
            break
    grad = H_sym @ x + g
    clamped = ((x <= lb + 1e-10) & (grad >= 0.0)) | ((x >= ub - 1e-10) & (grad <= 0.0))
    return x, ~clamped


def _tangent_diff_block(bundle: TaskBundle, side: str, q_a: np.ndarray, q_b: np.ndarray) -> np.ndarray:
    """Block tangent difference (q_a - q_b) in R^{nv_h}."""
    hs = bundle.hands[side]
    jnames = list(hs.arm_joints) + list(hs.finger_joints)
    nv = len(bundle.hands[side].arm_qvel_adr) + len(bundle.hands[side].finger_qvel_adr)
    dv = np.empty(nv, dtype=np.float64)
    qc = 0
    vc = 0
    for jn in jnames:
        sq, eq = bundle.joint_layout_q[jn]
        w = eq - sq
        if w == 7:
            dv[vc : vc + 3] = q_a[qc : qc + 3] - q_b[qc : qc + 3]
            rel = np_quat_mul(np_quat_conj(q_b[qc + 3 : qc + 7]), q_a[qc + 3 : qc + 7])
            dv[vc + 3 : vc + 6] = np_quat_to_rotvec(rel)
            qc += 7
            vc += 6
        else:
            dv[vc] = q_a[qc] - q_b[qc]
            qc += 1
            vc += 1
    return dv


def _apply_tangent_block(bundle: TaskBundle, side: str, q_base: np.ndarray, dq: np.ndarray) -> np.ndarray:
    hs = bundle.hands[side]
    jnames = list(hs.arm_joints) + list(hs.finger_joints)
    out = q_base.copy()
    qc = 0
    vc = 0
    for jn in jnames:
        sq, eq = bundle.joint_layout_q[jn]
        w = eq - sq
        if w == 7:
            out[qc : qc + 3] = q_base[qc : qc + 3] + dq[vc : vc + 3]
            out[qc + 3 : qc + 7] = np_quat_normalize(
                np_quat_mul(q_base[qc + 3 : qc + 7], np_rotvec_to_quat(dq[vc + 3 : vc + 6]))
            )
            qc += 7
            vc += 6
        else:
            out[qc] = q_base[qc] + dq[vc]
            qc += 1
            vc += 1
    return out


def _so3_inv_right_jacobian(phi: np.ndarray) -> np.ndarray:
    """Exact SO(3) inverse right Jacobian J_r^{-1}(phi) for right-trivialized Log(q_a^{-1} q_b) derivatives."""
    theta = float(np.linalg.norm(phi))
    skew = np.array(
        [[0.0, -phi[2], phi[1]], [phi[2], 0.0, -phi[0]], [-phi[1], phi[0], 0.0]],
        dtype=np.float64,
    )
    if theta < 1e-4:
        coef = (1.0 / 12.0) + (theta * theta) / 720.0
    else:
        half = 0.5 * theta
        coef = (1.0 - half / np.tan(half)) / (theta * theta)
    return np.eye(3, dtype=np.float64) + 0.5 * skew + coef * (skew @ skew)


def _linearize_step_worker(item: tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]):
    t, q_t, v_t, u_t, q_next_nom, v_next_nom = item
    model: mujoco.MjModel = _LIN_CTX["model"]
    bundle: TaskBundle = _LIN_CTX["bundle"]
    side: str = _LIN_CTX["side"]
    q_idx: np.ndarray = _LIN_CTX["q_idx"]
    v_idx: np.ndarray = _LIN_CTX["v_idx"]
    nv: int = _LIN_CTX["nv"]
    n_substeps: int = _LIN_CTX["n_substeps"]
    fd_eps: float = _LIN_CTX["fd_eps"]
    d: mujoco.MjData = _LIN_CTX["data"]
    v_to_q_local: np.ndarray = _LIN_CTX["v_to_q_local"]
    u_lo_abs: np.ndarray = _LIN_CTX["u_lo_abs"]
    u_hi_abs: np.ndarray = _LIN_CTX["u_hi_abs"]
    q_lo_abs: np.ndarray = _LIN_CTX["q_lo_abs"]
    q_hi_abs: np.ndarray = _LIN_CTX["q_hi_abs"]

    nx = 2 * nv
    A = np.zeros((nx, nx), dtype=np.float64)
    B = np.zeros((nx, nv), dtype=np.float64)

    def eval_one(qb: np.ndarray, vb: np.ndarray, ub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d.qpos[:] = model.qpos0
        d.qvel[:] = 0.0
        d.qpos[bundle.robot_qpos_indices] = qb
        d.qvel[bundle.robot_qvel_indices] = vb
        mujoco.mj_forward(model, d)
        step_control_interval(model, d, bundle, ub, n_substeps)
        return d.qpos[bundle.robot_qpos_indices].copy(), d.qvel[bundle.robot_qvel_indices].copy()

    # Boundary-safe FD on q_t (steps inward at upper joint limit to avoid unilateral limit kink!)
    for j in range(nv):
        step = fd_eps
        ql = int(v_to_q_local[j])
        if ql >= 0:
            val = float(q_t[q_idx[ql]])
            if val + fd_eps > q_hi_abs[j] and val - fd_eps >= q_lo_abs[j]:
                step = -fd_eps
        dq = np.zeros(nv, dtype=np.float64)
        dq[j] = step
        qp = q_t.copy()
        qp[q_idx] = _apply_tangent_block(bundle, side, q_t[q_idx], dq)
        qn, vn = eval_one(qp, v_t, u_t)
        A[:nv, j] = _tangent_diff_block(bundle, side, qn[q_idx], q_next_nom[q_idx]) / step
        A[nv:, j] = (vn[v_idx] - v_next_nom[v_idx]) / step

    for j in range(nv):
        vp = v_t.copy()
        vp[v_idx[j]] += fd_eps
        qn, vn = eval_one(q_t, vp, u_t)
        A[:nv, nv + j] = _tangent_diff_block(bundle, side, qn[q_idx], q_next_nom[q_idx]) / fd_eps
        A[nv:, nv + j] = (vn[v_idx] - v_next_nom[v_idx]) / fd_eps

    # Boundary-safe FD on u_t (prevents clipped B[:, j] == 0 when u_t[j] sits at ctrlrange upper bound!)
    for j in range(nv):
        step = fd_eps
        ql = int(v_to_q_local[j])
        if ql >= 0:
            val = float(u_t[q_idx[ql]])
            if val + fd_eps > u_hi_abs[j] and val - fd_eps >= u_lo_abs[j]:
                step = -fd_eps
        du = np.zeros(nv, dtype=np.float64)
        du[j] = step
        up = u_t.copy()
        up[q_idx] = _apply_tangent_block(bundle, side, u_t[q_idx], du)
        qn, vn = eval_one(q_t, v_t, up)
        B[:nv, j] = _tangent_diff_block(bundle, side, qn[q_idx], q_next_nom[q_idx]) / step
        B[nv:, j] = (vn[v_idx] - v_next_nom[v_idx]) / step

    return t, A, B


def _init_lin_worker() -> None:
    # Each forked worker gets its own reusable MjData
    _LIN_CTX["data"] = mujoco.MjData(_LIN_CTX["model"])


def optimize_hand_ilqr(
    model: mujoco.MjModel,
    bundle: TaskBundle,
    side: str,
    q_ref_full: np.ndarray,
    v_ref_full: np.ndarray,
    u_init_full: np.ndarray,
    control_dt: float,
    cfg_p2: dict,
) -> tuple[np.ndarray, dict]:
    """Run box-constrained whole-trajectory iLQR for a single hand block."""
    hs = bundle.hands[side]
    jnames = list(hs.arm_joints) + list(hs.finger_joints)
    q_cols: list[int] = []
    v_cols: list[int] = []
    u_lo = []
    u_hi = []
    q_lo = []
    q_hi = []
    v_to_q_local: list[int] = []
    pose_rot_v_starts: list[int] = []
    track_q_scale = []
    track_v_scale = []
    smooth_scale = []

    finger_set = set(hs.finger_joints)
    f_ps = float(cfg_p2.get("finger_pos_scale", 0.05))
    f_vs = float(cfg_p2.get("finger_vel_scale", 2.50))
    a_ps = float(cfg_p2.get("arm_pos_scale", 0.05))
    a_vs = float(cfg_p2.get("arm_vel_scale", 2.50))
    w_ps = float(cfg_p2.get("wrist_pos_scale", 0.01))
    w_rs = float(cfg_p2.get("wrist_rot_scale", 0.05))
    w_lvs = float(cfg_p2.get("wrist_lin_vel_scale", 0.50))
    w_avs = float(cfg_p2.get("wrist_ang_vel_scale", 2.50))
    sm_fs = float(cfg_p2.get("smoothness_finger_scale", 5.0))
    sm_wps = float(cfg_p2.get("smoothness_wrist_pos_scale", 2.0))
    sm_wrs = float(cfg_p2.get("smoothness_wrist_rot_scale", 10.0))

    q_loc_cursor = 0
    v_loc_cursor = 0
    for jn in jnames:
        sq, eq = bundle.joint_layout_q[jn]
        sv, ev = bundle.joint_layout_v[jn]
        q_cols.extend(range(sq, eq))
        v_cols.extend(range(sv, ev))
        if (eq - sq) == 7:
            u_lo.extend([-1e6] * 6)
            u_hi.extend([1e6] * 6)
            q_lo.extend([-1e6] * 6)
            q_hi.extend([1e6] * 6)
            v_to_q_local.extend([-1] * 6)
            pose_rot_v_starts.append(v_loc_cursor + 3)
            track_q_scale.extend([w_ps] * 3 + [w_rs] * 3)
            track_v_scale.extend([w_lvs] * 3 + [w_avs] * 3)
            smooth_scale.extend([sm_wps] * 3 + [sm_wrs] * 3)
            q_loc_cursor += 7
            v_loc_cursor += 6
        else:
            lo, hi = bundle.ctrl_range[jn]
            if not bundle.ctrl_limited[jn]:
                lo, hi = -1e6, 1e6
            u_lo.append(lo)
            u_hi.append(hi)
            jlo, jhi = bundle.jnt_range.get(jn, (-1e6, 1e6))
            q_lo.append(jlo)
            q_hi.append(jhi)
            v_to_q_local.append(q_loc_cursor)
            q_loc_cursor += 1
            v_loc_cursor += 1
            if jn in finger_set:
                track_q_scale.append(f_ps)
                track_v_scale.append(f_vs)
                smooth_scale.append(sm_fs)
            else:
                track_q_scale.append(a_ps)
                track_v_scale.append(a_vs)
                smooth_scale.append(sm_fs)

    q_idx = np.asarray(q_cols, dtype=int)
    v_idx = np.asarray(v_cols, dtype=int)
    nv = len(v_idx)
    u_lo_abs = np.asarray(u_lo, dtype=np.float64)
    u_hi_abs = np.asarray(u_hi, dtype=np.float64)
    q_lo_abs = np.asarray(q_lo, dtype=np.float64)
    q_hi_abs = np.asarray(q_hi, dtype=np.float64)
    v_to_q_local_arr = np.asarray(v_to_q_local, dtype=int)
    w_q = float(control_dt) / (np.asarray(track_q_scale, dtype=np.float64) ** 2)
    w_v = float(control_dt) / (np.asarray(track_v_scale, dtype=np.float64) ** 2)

    lam_a = float(cfg_p2.get("smoothness_lambda", 3.0e-6))
    h2 = control_dt * control_dt
    d_u_total = float(max(bundle.robot_v_dim, nv))
    w_smooth = (lam_a * control_dt / d_u_total) / ((np.asarray(smooth_scale, dtype=np.float64) * h2) ** 2)

    T = q_ref_full.shape[0]
    n_substeps = max(1, int(round(control_dt / model.opt.timestep)))
    fd_eps = float(cfg_p2.get("fd_eps", 1e-4))
    max_iters = int(cfg_p2.get("max_iters", 12))
    reg_init = float(cfg_p2.get("reg_init", 1e-6))
    reg_factor = float(cfg_p2.get("reg_factor", 10.0))
    reg_max = float(cfg_p2.get("reg_max", 1e4))
    alphas = list(cfg_p2.get("line_search_alphas", [1.0, 0.5, 0.25, 0.1, 0.05, 0.01]))
    min_rel = float(cfg_p2.get("min_rel_cost_improve", 1e-5))
    num_workers = max(1, int(cfg_p2.get("num_workers", 8)))

    def clamp_u_block(u_b: np.ndarray) -> np.ndarray:
        out = u_b.copy()
        qc = 0
        vc = 0
        for jn in jnames:
            sq, eq = bundle.joint_layout_q[jn]
            if (eq - sq) == 7:
                out[qc + 3 : qc + 7] = np_quat_normalize(out[qc + 3 : qc + 7])
                qc += 7
                vc += 6
            else:
                out[qc] = float(np.clip(out[qc], u_lo_abs[vc], u_hi_abs[vc]))
                qc += 1
                vc += 1
        return out

    def u_bounds_delta(u_nom: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lb = np.full(nv, -1e6, dtype=np.float64)
        ub = np.full(nv, 1e6, dtype=np.float64)
        qc = 0
        vc = 0
        for jn in jnames:
            sq, eq = bundle.joint_layout_q[jn]
            if (eq - sq) == 7:
                qc += 7
                vc += 6
            else:
                lb[vc] = u_lo_abs[vc] - u_nom[qc]
                ub[vc] = u_hi_abs[vc] - u_nom[qc]
                qc += 1
                vc += 1
        return lb, ub

    def rollout_block(u_seq_full: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        data = mujoco.MjData(model)
        data.qpos[:] = model.qpos0
        data.qvel[:] = 0.0
        data.qpos[bundle.robot_qpos_indices] = q_ref_full[0]
        # Match h2r-bench & Phase 3 frame-0 rest state (qvel = 0)
        v0 = np.zeros_like(v_ref_full[0])
        data.qvel[bundle.robot_qvel_indices] = v0
        mujoco.mj_forward(model, data)

        q_seq = np.empty((T, bundle.robot_q_dim), dtype=np.float64)
        v_seq = np.empty((T, bundle.robot_v_dim), dtype=np.float64)
        q_seq[0] = q_ref_full[0]
        v_seq[0] = v0

        cost = 0.0
        for t in range(T - 1):
            step_control_interval(model, data, bundle, u_seq_full[t], n_substeps)
            q_seq[t + 1] = data.qpos[bundle.robot_qpos_indices]
            v_seq[t + 1] = data.qvel[bundle.robot_qvel_indices]
            dq_e = _tangent_diff_block(bundle, side, q_seq[t + 1, q_idx], q_ref_full[t + 1, q_idx])
            dv_e = v_seq[t + 1, v_idx] - v_ref_full[t + 1, v_idx]
            cost += 0.5 * float(np.sum(w_q * dq_e * dq_e) + np.sum(w_v * dv_e * dv_e))
            if t >= 2:
                du1 = _tangent_diff_block(bundle, side, u_seq_full[t, q_idx], u_seq_full[t - 1, q_idx])
                du2 = _tangent_diff_block(bundle, side, u_seq_full[t - 1, q_idx], u_seq_full[t - 2, q_idx])
                d2u = du1 - du2
                cost += 0.5 * float(np.sum(w_smooth * d2u * d2u))
        return q_seq, v_seq, cost

    u_seq = u_init_full.copy()
    for t in range(T - 1):
        u_seq[t, q_idx] = clamp_u_block(u_seq[t, q_idx])

    q_seq, v_seq, cur_cost = rollout_block(u_seq)
    init_cost = cur_cost
    mu = reg_init

    use_aug = lam_a > 0.0
    nx = 2 * nv
    nxa = 4 * nv if use_aug else nx

    # Prepare module-level context for fork workers (avoids pickling MjModel)
    _LIN_CTX.clear()
    _LIN_CTX.update(
        {
            "model": model,
            "bundle": bundle,
            "side": side,
            "q_idx": q_idx,
            "v_idx": v_idx,
            "nv": nv,
            "n_substeps": n_substeps,
            "fd_eps": fd_eps,
            "v_to_q_local": v_to_q_local_arr,
            "u_lo_abs": u_lo_abs,
            "u_hi_abs": u_hi_abs,
            "q_lo_abs": q_lo_abs,
            "q_hi_abs": q_hi_abs,
            "data": mujoco.MjData(model),
        }
    )

    use_fork_pool = num_workers > 1 and (T - 1) >= 8 and "fork" in mp.get_all_start_methods()
    pool = (
        ProcessPoolExecutor(
            max_workers=min(num_workers, T - 1),
            mp_context=mp.get_context("fork"),
            initializer=_init_lin_worker,
        )
        if use_fork_pool
        else None
    )

    iters_done = 0
    try:
        for it in range(max_iters):
            iters_done = it + 1
            tasks = [
                (t, q_seq[t], v_seq[t], u_seq[t], q_seq[t + 1], v_seq[t + 1])
                for t in range(T - 1)
            ]
            A_list = [None] * (T - 1)
            B_list = [None] * (T - 1)
            if pool is not None:
                chunk = max(1, (T - 1) // (min(num_workers, T - 1) * 2))
                for t, A, B in pool.map(_linearize_step_worker, tasks, chunksize=chunk):
                    A_list[t] = A
                    B_list[t] = B
            else:
                for item in tasks:
                    t, A, B = _linearize_step_worker(item)
                    A_list[t] = A
                    B_list[t] = B

            accepted = False
            for _ in range(8):
                k_ff = [np.zeros(nv, dtype=np.float64) for _ in range(T - 1)]
                K_fb = [np.zeros((nv, nxa), dtype=np.float64) for _ in range(T - 1)]

                V_x = np.zeros(nxa, dtype=np.float64)
                V_xx = np.zeros((nxa, nxa), dtype=np.float64)
                dq_end = _tangent_diff_block(bundle, side, q_seq[T - 1, q_idx], q_ref_full[T - 1, q_idx])
                dv_end = v_seq[T - 1, v_idx] - v_ref_full[T - 1, v_idx]
                V_x[:nv] = w_q * dq_end
                V_x[nv : 2 * nv] = w_v * dv_end
                V_xx[:nv, :nv] = np.diag(w_q)
                V_xx[nv : 2 * nv, nv : 2 * nv] = np.diag(w_v)

                bp_ok = True
                max_k_norm = 0.0
                for t in range(T - 2, -1, -1):
                    A_t = A_list[t]
                    B_t = B_list[t]
                    if use_aug:
                        Aa = np.zeros((nxa, nxa), dtype=np.float64)
                        Aa[:nx, :nx] = A_t
                        Aa[3 * nv : 4 * nv, 2 * nv : 3 * nv] = np.eye(nv)
                        Ba = np.zeros((nxa, nv), dtype=np.float64)
                        Ba[:nx, :] = B_t
                        Ba[2 * nv : 3 * nv, :] = np.eye(nv)
                    else:
                        Aa = A_t
                        Ba = B_t

                    lx = np.zeros(nxa, dtype=np.float64)
                    lxx = np.zeros((nxa, nxa), dtype=np.float64)
                    lu = np.zeros(nv, dtype=np.float64)
                    luu = np.zeros((nv, nv), dtype=np.float64)
                    lux = np.zeros((nv, nxa), dtype=np.float64)

                    if t > 0:
                        dq_t = _tangent_diff_block(bundle, side, q_seq[t, q_idx], q_ref_full[t, q_idx])
                        dv_t = v_seq[t, v_idx] - v_ref_full[t, v_idx]
                        lx[:nv] = w_q * dq_t
                        lx[nv : 2 * nv] = w_v * dv_t
                        lxx[:nv, :nv] = np.diag(w_q)
                        lxx[nv : 2 * nv, nv : 2 * nv] = np.diag(w_v)

                    if use_aug and t >= 2:
                        du1 = _tangent_diff_block(bundle, side, u_seq[t, q_idx], u_seq[t - 1, q_idx])
                        du2 = _tangent_diff_block(bundle, side, u_seq[t - 1, q_idx], u_seq[t - 2, q_idx])
                        r_t = du1 - du2
                        W = np.diag(w_smooth)
                        if pose_rot_v_starts:
                            # Exact SO(3) inverse right/left Jacobians on wrist-rotation smoothness DOFs!
                            J0 = np.eye(nv, dtype=np.float64)
                            J1 = -2.0 * np.eye(nv, dtype=np.float64)
                            J2 = np.eye(nv, dtype=np.float64)
                            for rs in pose_rot_v_starts:
                                sl = slice(rs, rs + 3)
                                J0[sl, sl] = _so3_inv_right_jacobian(du1[sl])
                                J1[sl, sl] = -(_so3_inv_right_jacobian(-du1[sl]) + _so3_inv_right_jacobian(du2[sl]))
                                J2[sl, sl] = _so3_inv_right_jacobian(-du2[sl])
                            wr = w_smooth * r_t
                            lu += J0.T @ wr
                            lx[2 * nv : 3 * nv] += J1.T @ wr
                            lx[3 * nv : 4 * nv] += J2.T @ wr
                            luu += J0.T @ W @ J0
                            lxx[2 * nv : 3 * nv, 2 * nv : 3 * nv] += J1.T @ W @ J1
                            lxx[3 * nv : 4 * nv, 3 * nv : 4 * nv] += J2.T @ W @ J2
                            J1WJ2 = J1.T @ W @ J2
                            lxx[2 * nv : 3 * nv, 3 * nv : 4 * nv] += J1WJ2
                            lxx[3 * nv : 4 * nv, 2 * nv : 3 * nv] += J1WJ2.T
                            lux[:, 2 * nv : 3 * nv] += J0.T @ W @ J1
                            lux[:, 3 * nv : 4 * nv] += J0.T @ W @ J2
                        else:
                            lu += w_smooth * r_t
                            luu += W
                            lx[2 * nv : 3 * nv] += -2.0 * w_smooth * r_t
                            lx[3 * nv : 4 * nv] += w_smooth * r_t
                            lxx[2 * nv : 3 * nv, 2 * nv : 3 * nv] += 4.0 * W
                            lxx[3 * nv : 4 * nv, 3 * nv : 4 * nv] += W
                            lxx[2 * nv : 3 * nv, 3 * nv : 4 * nv] += -2.0 * W
                            lxx[3 * nv : 4 * nv, 2 * nv : 3 * nv] += -2.0 * W
                            lux[:, 2 * nv : 3 * nv] += -2.0 * W
                            lux[:, 3 * nv : 4 * nv] += W

                    Q_x = lx + Aa.T @ V_x
                    Q_u = lu + Ba.T @ V_x
                    Q_xx = lxx + Aa.T @ V_xx @ Aa
                    Q_ux = lux + Ba.T @ V_xx @ Aa
                    Q_uu = luu + Ba.T @ V_xx @ Ba
                    Q_uu_reg = 0.5 * (Q_uu + Q_uu.T) + mu * np.eye(nv)

                    try:
                        np.linalg.cholesky(Q_uu_reg)
                    except np.linalg.LinAlgError:
                        bp_ok = False
                        break

                    lb_d, ub_d = u_bounds_delta(u_seq[t, q_idx])
                    k_t, free_mask = _solve_box_qp(Q_uu_reg, Q_u, lb_d, ub_d)
                    K_t = np.zeros((nv, nxa), dtype=np.float64)
                    if np.any(free_mask):
                        H_ff = Q_uu_reg[np.ix_(free_mask, free_mask)]
                        Q_ux_f = Q_ux[free_mask, :]
                        L_ff = np.linalg.cholesky(H_ff)
                        K_t[free_mask, :] = -np.linalg.solve(L_ff.T, np.linalg.solve(L_ff, Q_ux_f))

                    k_ff[t] = k_t
                    K_fb[t] = K_t
                    kn = float(np.linalg.norm(k_t))
                    if kn > max_k_norm:
                        max_k_norm = kn

                    V_x = Q_x + K_t.T @ Q_uu @ k_t + K_t.T @ Q_u + Q_ux.T @ k_t
                    V_xx = Q_xx + K_t.T @ Q_uu @ K_t + K_t.T @ Q_ux + Q_ux.T @ K_t
                    V_xx = 0.5 * (V_xx + V_xx.T)

                if not bp_ok:
                    mu = min(mu * reg_factor, reg_max)
                    continue

                best_alpha = None
                best_q = None
                best_v = None
                best_u = None
                best_cost = cur_cost
                for alpha in alphas:
                    u_try = u_seq.copy()
                    q_try = np.empty_like(q_seq)
                    v_try = np.empty_like(v_seq)
                    q_try[0] = q_seq[0]
                    v_try[0] = v_seq[0]
                    d = mujoco.MjData(model)
                    d.qpos[:] = model.qpos0
                    d.qvel[:] = 0.0
                    d.qpos[bundle.robot_qpos_indices] = q_try[0]
                    d.qvel[bundle.robot_qvel_indices] = v_try[0]
                    mujoco.mj_forward(model, d)

                    du_prev1 = np.zeros(nv, dtype=np.float64)
                    du_prev2 = np.zeros(nv, dtype=np.float64)
                    cost_try = 0.0
                    for t in range(T - 1):
                        dx_cur = np.zeros(nxa, dtype=np.float64)
                        dx_cur[:nv] = _tangent_diff_block(bundle, side, q_try[t, q_idx], q_seq[t, q_idx])
                        dx_cur[nv : 2 * nv] = v_try[t, v_idx] - v_seq[t, v_idx]
                        if use_aug:
                            dx_cur[2 * nv : 3 * nv] = du_prev1
                            dx_cur[3 * nv : 4 * nv] = du_prev2
                        du_t = alpha * k_ff[t] + K_fb[t] @ dx_cur
                        u_new_b = clamp_u_block(_apply_tangent_block(bundle, side, u_seq[t, q_idx], du_t))
                        du_applied = _tangent_diff_block(bundle, side, u_new_b, u_seq[t, q_idx])
                        u_try[t, q_idx] = u_new_b
                        du_prev2 = du_prev1
                        du_prev1 = du_applied

                        step_control_interval(model, d, bundle, u_try[t], n_substeps)
                        q_try[t + 1] = d.qpos[bundle.robot_qpos_indices]
                        v_try[t + 1] = d.qvel[bundle.robot_qvel_indices]
                        dq_e = _tangent_diff_block(bundle, side, q_try[t + 1, q_idx], q_ref_full[t + 1, q_idx])
                        dv_e = v_try[t + 1, v_idx] - v_ref_full[t + 1, v_idx]
                        cost_try += 0.5 * float(np.sum(w_q * dq_e * dq_e) + np.sum(w_v * dv_e * dv_e))
                        if t >= 2:
                            d1 = _tangent_diff_block(bundle, side, u_try[t, q_idx], u_try[t - 1, q_idx])
                            d2 = _tangent_diff_block(bundle, side, u_try[t - 1, q_idx], u_try[t - 2, q_idx])
                            d2u = d1 - d2
                            cost_try += 0.5 * float(np.sum(w_smooth * d2u * d2u))

                    if cost_try < best_cost - 1e-10:
                        best_alpha = alpha
                        best_cost = cost_try
                        best_q = q_try
                        best_v = v_try
                        best_u = u_try
                        break

                if best_alpha is not None:
                    rel_improve = (cur_cost - best_cost) / max(cur_cost, 1e-9)
                    u_seq = best_u
                    q_seq = best_q
                    v_seq = best_v
                    cur_cost = best_cost
                    mu_before = mu
                    mu = max(mu / reg_factor, reg_init)
                    accepted = True
                    if rel_improve < min_rel and mu_before <= reg_init * 100.0:
                        return u_seq[:, q_idx], {
                            "side": side,
                            "iters": iters_done,
                            "init_cost": float(init_cost),
                            "final_cost": float(cur_cost),
                            "converged": True,
                        }
                    break
                else:
                    mu = min(mu * reg_factor, reg_max)
                    if mu >= reg_max:
                        break

            if not accepted:
                if max_k_norm < 1e-7:
                    return u_seq[:, q_idx], {
                        "side": side,
                        "iters": iters_done,
                        "init_cost": float(init_cost),
                        "final_cost": float(cur_cost),
                        "converged": True,
                    }
                break
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        _LIN_CTX.clear()

    return u_seq[:, q_idx], {
        "side": side,
        "iters": iters_done,
        "init_cost": float(init_cost),
        "final_cost": float(cur_cost),
        "converged": False,
    }
