"""3-step GPU SQP solver for Phase 1 Kinematic Retargeting (Appendix A-B.3).

Steps:
1. First frame: Open hand at demonstrated wrist pose (with arm IK if arm-mounted).
   Two-stage trust-region SQP: Stage 1a without hand-object collision, Stage 1b with all collisions.
2. Sequential pass: Each frame t takes 1 SQP step from frame t-1 (with backtracking & brief safety
   projection sub-steps if penetration exceeds tolerance).
   Uses C++ MuJoCo `mj_kinematics` + `mj_jac` + diagonally scaled NumPy Cholesky ADMM.
3. Whole-trajectory optimization: Joint SQP over all T frames in one GPU batch, solving
   a single temporally coupled QP on GPU (diagonally scaled batched ADMM with Gershgorin dominance)
   with strict acceptance (lower total objective AND every frame collision-free).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from lean_retarget.kinematic.collision import CollisionChecker
from lean_retarget.kinematic.skeleton import (
    build_keypoint_weights,
    build_skeleton_laplacian,
    eval_eq5_objective_and_gn,
)
from lean_retarget.math_utils import (
    np_quat_apply,
    np_quat_conj,
    np_quat_mul,
    np_quat_normalize,
    np_quat_to_rotvec,
    np_rotmat_to_quat,
    np_rotvec_to_quat,
    quat_conj,
    quat_mul,
    quat_to_rotvec,
)
from lean_retarget.robot_model import BatchedRobotKinematics
from lean_retarget.task_io import TaskBundle


def _solve_frame_qp_admm_np(
    H: np.ndarray,
    g: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    C: np.ndarray,
    rhs: np.ndarray,
    slack_penalty: float = 5000.0,
    admm_iters: int = 80,
    rho: float = 1.0,
) -> np.ndarray:
    """Sub-millisecond NumPy ADMM solver with per-coordinate Hessian-scaled penalty.

    Because keypoint residuals are in meters, finger-joint Hessian diagonals are ~0.003 while
    wrist translation diagonals are ~2.0. Per-coordinate rho_box scaling prevents 800x over-damping
    of finger joints during ADMM.
    """
    n = H.shape[0]
    m = C.shape[0]
    H_sym = 0.5 * (H + H.T)
    h_diag = np.maximum(np.diag(H_sym), 0.0)
    reg_vec = np.maximum(1e-6 * np.maximum(h_diag, 1e-3), 1e-6)
    H_reg = H_sym + np.diag(reg_vec)
    rho_box_vec = np.clip(0.25 * rho * h_diag, 1e-3, 1.0)

    if m > 0:
        C64 = C.astype(np.float64, copy=False)
        r64 = rhs.astype(np.float64, copy=False)
        c_row_norm2 = np.sum(C64 * C64, axis=1)
        pos_h = h_diag[h_diag > 1e-6]
        h_scale = float(np.median(pos_h)) if pos_h.size > 0 else 1e-2
        c_med = float(np.median(c_row_norm2)) if c_row_norm2.size > 0 else 1.0
        rho_con = max(25.0 * h_scale / max(c_med, 1e-4), 25.0)
        K = H_reg + np.diag(rho_box_vec) + rho_con * (C64.T @ C64)
        L = np.linalg.cholesky(K)
        z_box = np.zeros(n, dtype=np.float64)
        u_box = np.zeros(n, dtype=np.float64)
        z_con = np.zeros(m, dtype=np.float64)
        u_con = np.zeros(m, dtype=np.float64)
        w_s = float(slack_penalty)
        inv_ws = 1.0 / (rho_con + w_s)
        for _ in range(admm_iters):
            b = -g + rho_box_vec * (z_box - u_box) + rho_con * (C64.T @ (z_con - u_con))
            x = np.linalg.solve(L.T, np.linalg.solve(L, b))
            z_box = np.clip(x + u_box, lb, ub)
            u_box += x - z_box
            cx = C64 @ x
            v = cx + u_con
            z_low = (rho_con * v + w_s * r64) * inv_ws
            z_con = np.where(v >= r64, v, z_low)
            u_con += cx - z_con
        return np.clip(x, lb, ub)
    else:
        K = H_reg + np.diag(rho_box_vec)
        L = np.linalg.cholesky(K)
        z = np.zeros(n, dtype=np.float64)
        u = np.zeros(n, dtype=np.float64)
        for _ in range(max(admm_iters // 2, 30)):
            b = -g + rho_box_vec * (z - u)
            x = np.linalg.solve(L.T, np.linalg.solve(L, b))
            z = np.clip(x + u, lb, ub)
            u += x - z
        return np.clip(x, lb, ub)


def _solve_frame_qp_admm(
    H: torch.Tensor,
    g: torch.Tensor,
    lb: torch.Tensor,
    ub: torch.Tensor,
    C: torch.Tensor,
    rhs: torch.Tensor,
    slack_penalty: float = 5000.0,
    admm_iters: int = 80,
    rho: float = 1.0,
) -> torch.Tensor:
    """Tensor wrapper delegating single-frame QP to fast NumPy Cholesky ADMM."""
    x_np = _solve_frame_qp_admm_np(
        H.detach().cpu().numpy().astype(np.float64),
        g.detach().cpu().numpy().astype(np.float64),
        lb.detach().cpu().numpy().astype(np.float64),
        ub.detach().cpu().numpy().astype(np.float64),
        C.detach().cpu().numpy().astype(np.float64),
        rhs.detach().cpu().numpy().astype(np.float64),
        slack_penalty=slack_penalty,
        admm_iters=admm_iters,
        rho=rho,
    )
    return torch.from_numpy(x_np).to(device=H.device, dtype=H.dtype)


def _solve_coupled_trajectory_qp_gpu(
    H_diag: torch.Tensor,
    g_all: torch.Tensor,
    lb_all: torch.Tensor,
    ub_all: torch.Tensor,
    w_vel: torch.Tensor,
    w_acc: torch.Tensor,
    v_curr: torch.Tensor,
    contacts_list: list[tuple[torch.Tensor, torch.Tensor]],
    slack_penalty: float = 5000.0,
    admm_iters: int = 80,
    rho: float = 1.0,
) -> torch.Tensor:
    """Fully GPU-batched temporally coupled whole-trajectory QP via diagonally scaled ADMM."""
    T, nv = g_all.shape
    device = g_all.device
    dtype = g_all.dtype

    diag_vel = torch.zeros((T, nv), device=device, dtype=dtype)
    if T > 1:
        diag_vel[0] += 2.0 * w_vel
        diag_vel[-1] += 2.0 * w_vel
        if T > 2:
            diag_vel[1:-1] += 4.0 * w_vel

    diag_acc = torch.zeros((T, nv), device=device, dtype=dtype)
    if T > 2:
        if T == 3:
            diag_acc[0] += 2.0 * w_acc
            diag_acc[1] += 8.0 * w_acc
            diag_acc[2] += 2.0 * w_acc
        else:
            diag_acc[0] += 2.0 * w_acc
            diag_acc[1] += 10.0 * w_acc
            diag_acc[-2] += 10.0 * w_acc
            diag_acc[-1] += 2.0 * w_acc
            if T > 4:
                diag_acc[2:-2] += 12.0 * w_acc

    m_max = max((c[0].shape[0] for c in contacts_list), default=0)
    has_contacts = m_max > 0
    h_diag = torch.diagonal(H_diag, dim1=1, dim2=2).clamp_min(0.0)
    rho_box_t = (0.25 * rho * (h_diag + diag_vel + diag_acc)).clamp(1e-3, 1.0)
    rho_con = max(rho * 40.0, 40.0)

    if has_contacts:
        C_pad = torch.zeros((T, m_max, nv), device=device, dtype=dtype)
        rhs_pad = torch.full((T, m_max), -1e6, device=device, dtype=dtype)
        c_mask = torch.zeros((T, m_max), device=device, dtype=torch.bool)
        for t in range(T):
            Ct, rhst = contacts_list[t]
            mt = Ct.shape[0]
            if mt > 0:
                C_pad[t, :mt] = Ct
                rhs_pad[t, :mt] = rhst
                c_mask[t, :mt] = True

    split_diag = 2.05 * diag_vel + 3.05 * diag_acc
    K_all = 0.5 * (H_diag + H_diag.transpose(1, 2)) + torch.diag_embed(split_diag + rho_box_t + 1e-5)
    if has_contacts:
        K_all = K_all + rho_con * torch.bmm(C_pad.transpose(1, 2), C_pad)
    L_all = torch.linalg.cholesky(K_all)

    dq = torch.zeros((T, nv), device=device, dtype=dtype)
    z_box = torch.zeros((T, nv), device=device, dtype=dtype)
    u_box = torch.zeros((T, nv), device=device, dtype=dtype)
    if has_contacts:
        z_con = torch.zeros((T, m_max), device=device, dtype=dtype)
        u_con = torch.zeros((T, m_max), device=device, dtype=dtype)

    g_temp0 = torch.zeros((T, nv), device=device, dtype=dtype)
    if T > 1:
        vel = v_curr[1:] - v_curr[:-1]
        g_temp0[:-1] -= 2.0 * w_vel[None, :] * vel
        g_temp0[1:] += 2.0 * w_vel[None, :] * vel
    if T > 2:
        acc = v_curr[2:] - 2.0 * v_curr[1:-1] + v_curr[:-2]
        g_temp0[:-2] += 2.0 * w_acc[None, :] * acc
        g_temp0[1:-1] -= 4.0 * w_acc[None, :] * acc
        g_temp0[2:] += 2.0 * w_acc[None, :] * acc

    w_s = float(slack_penalty)
    alpha_or = 1.6  # Over-relaxation accelerates temporal coupling convergence
    for _ in range(admm_iters):
        gt = torch.zeros((T, nv), device=device, dtype=dtype)
        if T > 1:
            dv = dq[1:] - dq[:-1]
            gt[:-1] -= 2.0 * w_vel[None, :] * dv
            gt[1:] += 2.0 * w_vel[None, :] * dv
        if T > 2:
            da = dq[2:] - 2.0 * dq[1:-1] + dq[:-2]
            gt[:-2] += 2.0 * w_acc[None, :] * da
            gt[1:-1] -= 4.0 * w_acc[None, :] * da
            gt[2:] += 2.0 * w_acc[None, :] * da

        rhs_t = -(g_all + g_temp0 + gt - split_diag * dq) + rho_box_t * (z_box - u_box)
        if has_contacts:
            rhs_t = rhs_t + rho_con * torch.bmm(C_pad.transpose(1, 2), (z_con - u_con).unsqueeze(-1)).squeeze(-1)

        dq_new = torch.cholesky_solve(rhs_t.unsqueeze(-1), L_all).squeeze(-1)
        dq = dq_new

        dq_hat = alpha_or * dq + (1.0 - alpha_or) * z_box
        z_box = torch.clamp(dq_hat + u_box, lb_all, ub_all)
        u_box = u_box + (dq_hat - z_box)

        if has_contacts:
            cx = torch.bmm(C_pad, dq.unsqueeze(-1)).squeeze(-1)
            cx_hat = alpha_or * cx + (1.0 - alpha_or) * z_con
            v = cx_hat + u_con
            z_low = (rho_con * v + w_s * rhs_pad) / (rho_con + w_s)
            z_con = torch.where(c_mask, torch.where(v >= rhs_pad, v, z_low), torch.zeros_like(v))
            u_con = torch.where(c_mask, u_con + (cx_hat - z_con), torch.zeros_like(v))

    return torch.clamp(dq, lb_all, ub_all)


@dataclass
class SQPConfig:
    method: str = "lean"
    use_collisions: bool = True
    wrist_rot_weight: float = 0.05
    vel_weight: float = 0.004
    wrist_vel_weight: float = 0.002
    acc_weight: float = 0.015
    collision_activation_m: float = 0.006
    collision_margin_m: float = 0.0005
    collision_slack_penalty: float = 5000.0
    collision_tol_m: float = 0.0015
    first_frame_iters_stage1: int = 30
    first_frame_iters_stage2: int = 35
    seq_extra_iters: int = 1
    seq_projection_iters: int = 10
    whole_traj_iters: int = 12
    trust_region_joint_rad: float = 0.15
    trust_region_wrist_pos_m: float = 0.03
    trust_region_wrist_rot_rad: float = 0.25
    admm_iters: int = 80
    admm_rho: float = 1.0


class _FastSingleFrameEvaluator:
    """C++ MuJoCo single-frame Eq. (5) + wrist orientation evaluator (~0.1 ms/frame)."""

    def __init__(
        self,
        bundle: TaskBundle,
        fk: BatchedRobotKinematics,
        L_np: np.ndarray,
        w_pos_np: np.ndarray,
        w_hand_np: np.ndarray,
        wrist_rot_weight: float,
    ) -> None:
        self.bundle = bundle
        self.fk = fk
        self.model = bundle.model
        self.data = mujoco.MjData(self.model)
        self.L = L_np
        self.w_pos = w_pos_np
        self.w_hand = w_hand_np
        self.active_h = np.nonzero(w_hand_np > 0)[0]
        self.L_act = L_np[self.active_h]
        self.wh_act = w_hand_np[self.active_h]
        self.wrist_rot_weight = float(wrist_rot_weight)
        self.jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self.jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        self.rv_idx = bundle.robot_qvel_indices
        self.rq_idx = bundle.robot_qpos_indices
        self.nv = bundle.robot_v_dim
        self.offsets_np = {s: hb.local_offsets.cpu().numpy().astype(np.float64) for s, hb in fk.hand_bindings.items()}
        self.wf_quat_np = {s: hb.wrist_frame_quat.cpu().numpy().astype(np.float64) for s, hb in fk.hand_bindings.items()}

    def eval(
        self,
        robot_q: np.ndarray,
        mano_kp_t: dict[str, np.ndarray],
        wrist_quat_tgt_t: dict[str, np.ndarray],
        need_derivs: bool = True,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[self.rq_idx] = robot_q
        mujoco.mj_kinematics(self.model, self.data)
        if need_derivs:
            mujoco.mj_comPos(self.model, self.data)

        cost = 0.0
        grad = np.zeros(self.nv, dtype=np.float64)
        H = np.zeros((self.nv, self.nv), dtype=np.float64)

        for side in self.bundle.active_sides:
            hb = self.fk.hand_bindings[side]
            offs = self.offsets_np[side]
            kp = np.empty((21, 3), dtype=np.float64)
            J = np.zeros((21, 3, self.nv), dtype=np.float64) if need_derivs else None
            for k in range(21):
                bid = hb.body_ids[k]
                pw = self.data.xpos[bid] + np_quat_apply(self.data.xquat[bid], offs[k])
                kp[k] = pw
                if need_derivs:
                    mujoco.mj_jac(self.model, self.data, self.jacp, None, pw, bid)
                    J[k] = self.jacp[:, self.rv_idx]

            E = kp - mano_kp_t[side]
            S = self.L @ E
            cost += float(np.sum(self.w_pos[:, None] * E * E) + np.sum(self.w_hand[:, None] * S * S))

            if need_derivs:
                g_pos = 2.0 * np.einsum("kcv,kc->v", J, self.w_pos[:, None] * E)
                J_flat = J.reshape(63, self.nv)
                swp = np.repeat(np.sqrt(self.w_pos), 3)[:, None]
                Jwp = J_flat * swp
                H += 2.0 * (Jwp.T @ Jwp)
                grad += g_pos

                if len(self.active_h) > 0:
                    S_act = S[self.active_h]
                    J_S = np.einsum("ak,kcv->acv", self.L_act, J)
                    grad += 2.0 * np.einsum("acv,ac->v", J_S, self.wh_act[:, None] * S_act)
                    J_S_flat = J_S.reshape(len(self.active_h) * 3, self.nv)
                    swh = np.repeat(np.sqrt(self.wh_act), 3)[:, None]
                    Jwh = J_S_flat * swh
                    H += 2.0 * (Jwh.T @ Jwh)

            if self.wrist_rot_weight > 0.0:
                wb = hb.wrist_body_id
                wq = np_quat_normalize(np_quat_mul(self.data.xquat[wb], self.wf_quat_np[side]))
                er = np_quat_to_rotvec(np_quat_mul(wq, np_quat_conj(wrist_quat_tgt_t[side])))
                w_r = self.wrist_rot_weight * 0.005
                cost += float(w_r * np.dot(er, er))
                if need_derivs:
                    mujoco.mj_jacBody(self.model, self.data, None, self.jacr, wb)
                    Jr = self.jacr[:, self.rv_idx]
                    grad += 2.0 * w_r * (Jr.T @ er)
                    H += 2.0 * w_r * (Jr.T @ Jr)

        return cost, grad, H


def _apply_tangent_np(bundle: TaskBundle, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
    out = q.copy()
    for jn, jc in zip(bundle.joint_names, bundle.joint_controls):
        sq, _ = bundle.joint_layout_q[jn]
        sv, _ = bundle.joint_layout_v[jn]
        if jc == "pose":
            out[sq : sq + 3] = q[sq : sq + 3] + dq[sv : sv + 3]
            out[sq + 3 : sq + 7] = np_quat_normalize(
                np_quat_mul(q[sq + 3 : sq + 7], np_rotvec_to_quat(dq[sv + 3 : sv + 6]))
            )
        else:
            lo, hi = bundle.jnt_range.get(jn, bundle.ctrl_range[jn])
            out[sq] = float(np.clip(q[sq] + dq[sv], lo, hi))
    return out


def _tangent_diff_np(bundle: TaskBundle, q_a: np.ndarray, q_b: np.ndarray) -> np.ndarray:
    dv = np.empty(bundle.robot_v_dim, dtype=np.float64)
    for jn, jc in zip(bundle.joint_names, bundle.joint_controls):
        sq, _ = bundle.joint_layout_q[jn]
        sv, _ = bundle.joint_layout_v[jn]
        if jc == "pose":
            dv[sv : sv + 3] = q_a[sq : sq + 3] - q_b[sq : sq + 3]
            dv[sv + 3 : sv + 6] = np_quat_to_rotvec(
                np_quat_mul(np_quat_conj(q_b[sq + 3 : sq + 7]), q_a[sq + 3 : sq + 7])
            )
        else:
            dv[sv] = q_a[sq] - q_b[sq]
    return dv


def _trust_region_bounds_np(
    bundle: TaskBundle, robot_q: np.ndarray, cfg: SQPConfig, scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    lb = np.zeros(bundle.robot_v_dim, dtype=np.float64)
    ub = np.zeros(bundle.robot_v_dim, dtype=np.float64)
    active_joints = set()
    for side in bundle.active_sides:
        hs = bundle.hands[side]
        active_joints.update(hs.arm_joints)
        active_joints.update(hs.finger_joints)
    for jn, jc in zip(bundle.joint_names, bundle.joint_controls):
        sq, _ = bundle.joint_layout_q[jn]
        sv, ev = bundle.joint_layout_v[jn]
        if jn not in active_joints:
            continue
        if jc == "pose":
            tr_p = cfg.trust_region_wrist_pos_m * scale
            tr_r = cfg.trust_region_wrist_rot_rad * scale
            lb[sv : sv + 3] = -tr_p
            ub[sv : sv + 3] = tr_p
            lb[sv + 3 : sv + 6] = -tr_r
            ub[sv + 3 : sv + 6] = tr_r
        else:
            tr_j = cfg.trust_region_joint_rad * scale
            lo, hi = bundle.jnt_range.get(jn, bundle.ctrl_range[jn])
            q_cur = robot_q[sq]
            lb[sv] = max(lo - q_cur, -tr_j)
            ub[sv] = min(hi - q_cur, tr_j)
    return lb, ub


def build_initial_robot_q0(
    bundle: TaskBundle,
    demo_rs: dict,
    fk: BatchedRobotKinematics,
) -> np.ndarray:
    """Open hand at demonstrated wrist pose (composing wrist_frame_in_body, with arm IK if arm-mounted)."""
    q0 = bundle.parked_robot_q.copy()
    for side in bundle.active_sides:
        hs = bundle.hands[side]
        w_pos = demo_rs["mano_joints"][side][0, 0]
        w_mano_q = demo_rs["mano_wrist_quat"][side][0]
        q_mw_inv = np_rotmat_to_quat(hs.mano_axes_in_wrist.T)
        w_quat = np_quat_normalize(np_quat_mul(w_mano_q, q_mw_inv))

        if hs.arm_control == "pose":
            jn = hs.arm_joints[0]
            sq, _ = bundle.joint_layout_q[jn]
            wf = np.asarray(hs.wrist_frame_in_body, dtype=np.float64)
            q_body = np_quat_normalize(np_quat_mul(w_quat, np_quat_conj(wf[3:7])))
            p_body = w_pos - np_quat_apply(q_body, wf[:3])
            q0[sq : sq + 3] = p_body
            q0[sq + 3 : sq + 7] = q_body
        else:
            q_t = torch.tensor(q0, dtype=torch.float32, device=fk.device)
            p_tgt = torch.tensor(w_pos, dtype=torch.float32, device=fk.device)
            q_tgt = torch.tensor(w_quat, dtype=torch.float32, device=fk.device)
            arm_v_idx = [bundle.joint_layout_v[jn][0] for jn in hs.arm_joints]
            for _ in range(30):
                kp_p, kp_j, wq, wrj = fk.compute_points_and_jacobians(q_t)
                ep = kp_p[side][0] - p_tgt
                er = quat_to_rotvec(quat_mul(wq[side], quat_conj(q_tgt)))
                Jp = kp_j[side][0, :, arm_v_idx]
                Jr = wrj[side][:, arm_v_idx]
                J = torch.cat([Jp, 0.2 * Jr], dim=0)
                e = torch.cat([ep, 0.2 * er], dim=0)
                H = J.T @ J + 1e-3 * torch.eye(len(arm_v_idx), device=fk.device)
                step_arm = torch.linalg.solve(H, -(J.T @ e))
                dq = torch.zeros(fk.n_v, dtype=torch.float32, device=fk.device)
                dq[arm_v_idx] = step_arm.clamp(-0.2, 0.2)
                q_t = fk.apply_tangent_step(q_t, dq)
            q0 = q_t.detach().cpu().numpy()

        for jn in hs.finger_joints:
            sq, _ = bundle.joint_layout_q[jn]
            lo, hi = bundle.jnt_range.get(jn, bundle.ctrl_range[jn])
            q0[sq] = float(np.clip(0.05 if hi > 0.1 else 0.0, lo, hi))
    return q0


def _build_temporal_weights(
    bundle: TaskBundle, cfg: SQPConfig, dt: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    # Scale cleanly with dt referenced to 120 Hz so behavior is timestep-invariant
    scale_dt = (1.0 / 120.0) / max(float(dt), 1e-6)
    s_vel = scale_dt * scale_dt
    s_acc = s_vel * s_vel
    w_vel = torch.zeros(bundle.robot_v_dim, dtype=torch.float32, device=device)
    w_acc = torch.zeros(bundle.robot_v_dim, dtype=torch.float32, device=device)
    active_joints = set()
    active_fingers = set()
    for side in bundle.active_sides:
        hs = bundle.hands[side]
        active_joints.update(hs.arm_joints)
        active_joints.update(hs.finger_joints)
        active_fingers.update(hs.finger_joints)
    for jn, jc in zip(bundle.joint_names, bundle.joint_controls):
        if jn not in active_joints:
            continue
        sv, _ = bundle.joint_layout_v[jn]
        if jc == "pose":
            w_vel[sv : sv + 3] = cfg.wrist_vel_weight * 50.0 * s_vel
            w_vel[sv + 3 : sv + 6] = cfg.wrist_vel_weight * s_vel
            w_acc[sv : sv + 3] = cfg.wrist_vel_weight * 25.0 * s_acc
            w_acc[sv + 3 : sv + 6] = cfg.wrist_vel_weight * 0.5 * s_acc
        else:
            w_vel[sv] = cfg.vel_weight * s_vel
            if jn in active_fingers:
                w_acc[sv] = cfg.acc_weight * s_acc
            else:
                w_acc[sv] = 0.5 * cfg.acc_weight * s_acc
    return w_vel, w_acc


def _build_trust_region_bounds(
    bundle: TaskBundle,
    fk: BatchedRobotKinematics,
    robot_q: torch.Tensor,
    cfg: SQPConfig,
    scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = robot_q.device
    shape = robot_q.shape[:-1] + (fk.n_v,)
    lb = torch.zeros(shape, dtype=torch.float32, device=device)
    ub = torch.zeros(shape, dtype=torch.float32, device=device)
    active_joints = set()
    for side in bundle.active_sides:
        hs = bundle.hands[side]
        active_joints.update(hs.arm_joints)
        active_joints.update(hs.finger_joints)
    for jn, jc in zip(bundle.joint_names, bundle.joint_controls):
        sq, _ = bundle.joint_layout_q[jn]
        sv, ev = bundle.joint_layout_v[jn]
        if jn not in active_joints:
            continue
        if jc == "pose":
            tr_p = cfg.trust_region_wrist_pos_m * scale
            tr_r = cfg.trust_region_wrist_rot_rad * scale
            lb[..., sv : sv + 3] = -tr_p
            ub[..., sv : sv + 3] = tr_p
            lb[..., sv + 3 : sv + 6] = -tr_r
            ub[..., sv + 3 : sv + 6] = tr_r
        else:
            tr_j = cfg.trust_region_joint_rad * scale
            lo, hi = bundle.jnt_range.get(jn, bundle.ctrl_range[jn])
            q_cur = robot_q[..., sq]
            lb[..., sv] = torch.maximum(lo - q_cur, torch.full_like(q_cur, -tr_j))
            ub[..., sv] = torch.minimum(hi - q_cur, torch.full_like(q_cur, tr_j))
    return lb, ub


def _eval_frame_geom_and_wrist(
    bundle: TaskBundle,
    fk: BatchedRobotKinematics,
    robot_q: torch.Tensor,
    mano_kp_t: dict[str, torch.Tensor],
    wrist_quat_tgt_t: dict[str, torch.Tensor],
    L: torch.Tensor,
    w_pos: torch.Tensor,
    w_hand: torch.Tensor,
    wrist_rot_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    single = robot_q.ndim == 1
    if single:
        robot_q = robot_q.unsqueeze(0)
        mano_kp_t = {s: v.unsqueeze(0) for s, v in mano_kp_t.items()}
        wrist_quat_tgt_t = {s: v.unsqueeze(0) for s, v in wrist_quat_tgt_t.items()}
    T = robot_q.shape[0]
    nv = fk.n_v
    device = fk.device
    kp_p, kp_j, wq, wrj = fk.compute_points_and_jacobians(robot_q)

    cost = torch.zeros(T, dtype=torch.float32, device=device)
    grad = torch.zeros((T, nv), dtype=torch.float32, device=device)
    H = torch.zeros((T, nv, nv), dtype=torch.float32, device=device)

    for side in bundle.active_sides:
        c, g, h = eval_eq5_objective_and_gn(kp_p[side], mano_kp_t[side], kp_j[side], L, w_pos, w_hand)
        cost = cost + c
        grad = grad + g
        H = H + h
        if wrist_rot_weight > 0.0:
            er = quat_to_rotvec(quat_mul(wq[side], quat_conj(wrist_quat_tgt_t[side])))
            w_r = float(wrist_rot_weight) * 0.005
            cost = cost + w_r * torch.sum(er * er, dim=-1)
            grad = grad + 2.0 * w_r * torch.einsum("tcv,tc->tv", wrj[side], er)
            H = H + 2.0 * w_r * torch.bmm(wrj[side].transpose(1, 2), wrj[side])

    if single:
        return cost[0], grad[0], H[0]
    return cost, grad, H


def _eval_total_traj_objective(
    bundle: TaskBundle,
    fk: BatchedRobotKinematics,
    q_traj: torch.Tensor,
    mano_kp_all: dict[str, torch.Tensor],
    wrist_quat_tgt_all: dict[str, torch.Tensor],
    L: torch.Tensor,
    w_pos: torch.Tensor,
    w_hand: torch.Tensor,
    w_vel: torch.Tensor,
    w_acc: torch.Tensor,
    wrist_rot_weight: float,
) -> float:
    T = q_traj.shape[0]
    kp_p, _, wq, _ = fk.compute_points_and_jacobians(q_traj)
    total = 0.0
    for side in bundle.active_sides:
        E = kp_p[side] - mano_kp_all[side]
        S = torch.einsum("ij,tjc->tic", L, E)
        geom = torch.sum(w_pos[None, :, None] * E * E) + torch.sum(w_hand[None, :, None] * S * S)
        total += float(geom.item())
        if wrist_rot_weight > 0.0:
            er = quat_to_rotvec(quat_mul(wq[side], quat_conj(wrist_quat_tgt_all[side])))
            total += float((wrist_rot_weight * 0.005 * torch.sum(er * er)).item())
    if T > 1:
        dv = fk.tangent_diff(q_traj[1:], q_traj[:-1])
        total += float(torch.sum(w_vel[None, :] * dv * dv).item())
    if T > 2:
        dv1 = fk.tangent_diff(q_traj[1:-1], q_traj[:-2])
        dv2 = fk.tangent_diff(q_traj[2:], q_traj[1:-1])
        da = dv2 - dv1
        total += float(torch.sum(w_acc[None, :] * da * da).item())
    return total


def solve_lean_kinematic_sqp(
    bundle: TaskBundle,
    demo_rs: dict,
    fk: BatchedRobotKinematics,
    checker: CollisionChecker,
    cfg_p1: dict,
) -> tuple[np.ndarray, dict]:
    """Run the 3-step SQP solver: fast C++ Step 1 & Step 2 + batched GPU Step 3."""
    device = fk.device
    cfg = SQPConfig(
        method=str(cfg_p1.get("method", "lean")),
        use_collisions=(str(cfg_p1.get("method", "lean")) != "flashchord"),
        wrist_rot_weight=float(cfg_p1.get("wrist_rot_weight", 0.05)),
        vel_weight=float(cfg_p1.get("vel_weight", 0.004)),
        wrist_vel_weight=float(cfg_p1.get("wrist_vel_weight", 0.002)),
        acc_weight=float(cfg_p1.get("acc_weight", 0.015)),
        collision_activation_m=float(cfg_p1.get("collision_activation_m", 0.006)),
        collision_margin_m=float(cfg_p1.get("collision_margin_m", 0.0005)),
        collision_slack_penalty=float(cfg_p1.get("collision_slack_penalty", 5000.0)),
        collision_tol_m=float(cfg_p1.get("collision_tol_m", 0.0015)),
        first_frame_iters_stage1=int(cfg_p1.get("first_frame_iters_stage1", 30)),
        first_frame_iters_stage2=int(cfg_p1.get("first_frame_iters_stage2", 35)),
        seq_extra_iters=int(cfg_p1.get("seq_extra_iters", 1)),
        seq_projection_iters=int(cfg_p1.get("seq_projection_iters", 10)),
        whole_traj_iters=int(cfg_p1.get("whole_traj_iters", 12)),
        trust_region_joint_rad=float(cfg_p1.get("trust_region_joint_rad", 0.15)),
        trust_region_wrist_pos_m=float(cfg_p1.get("trust_region_wrist_pos_m", 0.03)),
        trust_region_wrist_rot_rad=float(cfg_p1.get("trust_region_wrist_rot_rad", 0.25)),
        admm_iters=int(cfg_p1.get("admm_iters", 160)),
        admm_rho=float(cfg_p1.get("admm_rho", 1.0)),
    )

    T = len(demo_rs["time_s"])
    dt = float(demo_rs["dt"])
    L = build_skeleton_laplacian(device=device)
    w_pos, w_hand = build_keypoint_weights(cfg_p1, device=device)
    w_vel, w_acc = _build_temporal_weights(bundle, cfg, dt, device=device)

    L_np = L.cpu().numpy().astype(np.float64)
    w_pos_np = w_pos.cpu().numpy().astype(np.float64)
    w_hand_np = w_hand.cpu().numpy().astype(np.float64)
    w_vel_np = w_vel.cpu().numpy().astype(np.float64)

    mano_kp_np: dict[str, np.ndarray] = {}
    wrist_quat_tgt_np: dict[str, np.ndarray] = {}
    mano_kp_all: dict[str, torch.Tensor] = {}
    wrist_quat_tgt_all: dict[str, torch.Tensor] = {}
    for side in bundle.active_sides:
        kp = demo_rs["mano_joints"][side].copy()
        kp[:, 16:21] = demo_rs["mano_tips"][side]
        mano_kp_np[side] = kp
        mano_kp_all[side] = torch.tensor(kp, dtype=torch.float32, device=device)

        hs = bundle.hands[side]
        q_mw_inv = np_rotmat_to_quat(hs.mano_axes_in_wrist.T)
        wq_tgt = np.stack([np_quat_mul(q, q_mw_inv) for q in demo_rs["mano_wrist_quat"][side]], axis=0)
        wrist_quat_tgt_np[side] = wq_tgt
        wrist_quat_tgt_all[side] = torch.tensor(wq_tgt, dtype=torch.float32, device=device)

    obj_qpos_seq = demo_rs["obj_qpos_seq"]
    eval_cpu = _FastSingleFrameEvaluator(bundle, fk, L_np, w_pos_np, w_hand_np, cfg.wrist_rot_weight)
    q_traj_np = np.empty((T, fk.n_q), dtype=np.float64)
    empty_C = np.zeros((0, fk.n_v), dtype=np.float32)
    empty_r = np.zeros((0,), dtype=np.float32)

    def query_c_np(q_rob: np.ndarray, t_idx: int, include_ho: bool) -> tuple[np.ndarray, np.ndarray, float]:
        full = obj_qpos_seq[t_idx].copy()
        full[bundle.robot_qpos_indices] = q_rob
        return checker._query_constraints_numpy(
            checker.query_data, checker._jacp1, checker._jacp2, full,
            cfg.collision_activation_m, cfg.collision_margin_m, include_ho, 256,
        )

    # --------------------------------------------------------------------------
    # Step 1: First frame (2-stage trust-region SQP)
    # --------------------------------------------------------------------------
    q_cur = build_initial_robot_q0(bundle, demo_rs, fk)
    mkp0 = {s: mano_kp_np[s][0] for s in bundle.active_sides}
    wq0 = {s: wrist_quat_tgt_np[s][0] for s in bundle.active_sides}

    # Stage 1a: without hand-object collisions (table & self collisions still enforced cleanly)
    tr_scale = 1.0
    for _ in range(cfg.first_frame_iters_stage1):
        c_val, g, H = eval_cpu.eval(q_cur, mkp0, wq0, need_derivs=True)
        lb, ub = _trust_region_bounds_np(bundle, q_cur, cfg, scale=tr_scale)
        if cfg.use_collisions:
            C, rhs, pen_cur = query_c_np(q_cur, 0, include_ho=False)
        else:
            C, rhs, pen_cur = empty_C, empty_r, 0.0
        dq = _solve_frame_qp_admm_np(H, g, lb, ub, C, rhs, cfg.collision_slack_penalty, cfg.admm_iters, cfg.admm_rho)
        q_try = _apply_tangent_np(bundle, q_cur, dq)
        c_try, _, _ = eval_cpu.eval(q_try, mkp0, wq0, need_derivs=False)
        if cfg.use_collisions:
            full_try = obj_qpos_seq[0].copy()
            full_try[bundle.robot_qpos_indices] = q_try
            pen_try = checker.max_penetration(full_try, include_hand_obj=False)
            ok = (pen_try <= max(cfg.collision_tol_m, pen_cur)) and (c_try <= c_val + 1e-7 or pen_try < pen_cur - 1e-5)
        else:
            ok = c_try <= c_val + 1e-9
        if ok:
            q_cur = q_try
            tr_scale = min(tr_scale * 1.2, 2.0)
            if abs(c_val - c_try) < 1e-8 and pen_cur <= cfg.collision_tol_m:
                break
        else:
            tr_scale = max(tr_scale * 0.5, 0.02)

    # Stage 1b: with ALL collisions (guaranteed feasibility projection if penetrating)
    if cfg.use_collisions:
        tr_scale = 1.0
        for _ in range(cfg.first_frame_iters_stage2):
            c_val, g, H = eval_cpu.eval(q_cur, mkp0, wq0, need_derivs=True)
            lb, ub = _trust_region_bounds_np(bundle, q_cur, cfg, scale=tr_scale)
            C, rhs, max_pen = query_c_np(q_cur, 0, include_ho=True)
            if max_pen > cfg.collision_tol_m:
                H_proj = 0.05 * H + 0.005 * np.eye(fk.n_v)
                g_proj = 0.05 * g
                dq = _solve_frame_qp_admm_np(H_proj, g_proj, lb, ub, C, rhs, 50000.0, cfg.admm_iters, cfg.admm_rho)
            else:
                dq = _solve_frame_qp_admm_np(H, g, lb, ub, C, rhs, cfg.collision_slack_penalty, cfg.admm_iters, cfg.admm_rho)
            q_try = _apply_tangent_np(bundle, q_cur, dq)
            full_try = obj_qpos_seq[0].copy()
            full_try[bundle.robot_qpos_indices] = q_try
            pen_try = checker.max_penetration(full_try, include_hand_obj=True)
            c_try, _, _ = eval_cpu.eval(q_try, mkp0, wq0, need_derivs=False)
            if max_pen > cfg.collision_tol_m:
                if pen_try < max_pen - 1e-6:
                    q_cur = q_try
                    tr_scale = min(tr_scale * 1.15, 1.5)
                else:
                    tr_scale = max(tr_scale * 0.5, 0.02)
            else:
                if pen_try <= cfg.collision_tol_m and c_try <= c_val + 1e-8:
                    q_cur = q_try
                    tr_scale = min(tr_scale * 1.15, 1.5)
                    if abs(c_val - c_try) < 1e-8:
                        break
                else:
                    tr_scale = max(tr_scale * 0.5, 0.02)
    q_traj_np[0] = q_cur

    # --------------------------------------------------------------------------
    # Step 2: Sequential pass (1 SQP step per frame from previous frame + safe projection)
    # --------------------------------------------------------------------------
    for t in range(1, T):
        q_prev = q_traj_np[t - 1]
        q_t = q_prev.copy()
        mkpt = {s: mano_kp_np[s][t] for s in bundle.active_sides}
        wqt = {s: wrist_quat_tgt_np[s][t] for s in bundle.active_sides}
        n_steps = max(1, cfg.seq_extra_iters)
        max_sub = n_steps + (cfg.seq_projection_iters if cfg.use_collisions else 0)
        for s_idx in range(max_sub):
            _, g, H = eval_cpu.eval(q_t, mkpt, wqt, need_derivs=True)
            dv = _tangent_diff_np(bundle, q_t, q_prev)
            g += 2.0 * w_vel_np * dv
            H += np.diag(2.0 * w_vel_np)
            lb, ub = _trust_region_bounds_np(bundle, q_t, cfg, scale=0.8)
            if cfg.use_collisions:
                C, rhs, max_pen = query_c_np(q_t, t, include_ho=True)
            else:
                C, rhs, max_pen = empty_C, empty_r, 0.0
            if s_idx >= n_steps and max_pen <= cfg.collision_tol_m:
                break
            if s_idx >= n_steps and max_pen > cfg.collision_tol_m:
                dq = _solve_frame_qp_admm_np(
                    0.05 * H + 0.005 * np.eye(fk.n_v), 0.05 * g, lb, ub, C, rhs, 50000.0, 60, cfg.admm_rho
                )
            else:
                dq = _solve_frame_qp_admm_np(H, g, lb, ub, C, rhs, cfg.collision_slack_penalty, 60, cfg.admm_rho)

            if cfg.use_collisions:
                # Line-search / accept step without diving into penetration
                accepted_sub = False
                for alpha in (1.0, 0.5, 0.25):
                    q_try = _apply_tangent_np(bundle, q_t, alpha * dq)
                    full_try = obj_qpos_seq[t].copy()
                    full_try[bundle.robot_qpos_indices] = q_try
                    pen_try = checker.max_penetration(full_try, include_hand_obj=True)
                    if s_idx < n_steps:
                        if pen_try <= max(0.0005, max_pen + 0.0003):
                            q_t = q_try
                            accepted_sub = True
                            break
                    else:
                        if pen_try <= cfg.collision_tol_m or pen_try < max_pen - 1e-6:
                            q_t = q_try
                            accepted_sub = True
                            break
                if not accepted_sub and s_idx == 0:
                    # Fallback to small guarded step if frame object moved into hand
                    q_try = _apply_tangent_np(bundle, q_t, 0.25 * dq)
                    full_try = obj_qpos_seq[t].copy()
                    full_try[bundle.robot_qpos_indices] = q_try
                    if checker.max_penetration(full_try, include_hand_obj=True) <= max_pen + 0.0008:
                        q_t = q_try
            else:
                q_t = _apply_tangent_np(bundle, q_t, dq)
        q_traj_np[t] = q_t

    q_traj = torch.tensor(q_traj_np, dtype=torch.float32, device=device)
    seq_obj = _eval_total_traj_objective(
        bundle, fk, q_traj, mano_kp_all, wrist_quat_tgt_all, L, w_pos, w_hand, w_vel, w_acc, cfg.wrist_rot_weight
    )
    seq_pens = checker.max_penetration_trajectory(q_traj_np, obj_qpos_seq)
    seq_max_pen = float(np.max(seq_pens))

    # --------------------------------------------------------------------------
    # Step 3: Whole-trajectory joint SQP on GPU (batched over all T frames!)
    # --------------------------------------------------------------------------
    cur_obj = seq_obj
    cur_pens_max = seq_max_pen if cfg.use_collisions else 0.0
    tr_scale = 1.0
    accepted_iters = 0
    for _ in range(cfg.whole_traj_iters):
        _, g_all, H_all = _eval_frame_geom_and_wrist(
            bundle, fk, q_traj, mano_kp_all, wrist_quat_tgt_all, L, w_pos, w_hand, cfg.wrist_rot_weight
        )
        if cfg.use_collisions:
            contacts_list = checker.contact_constraints_trajectory(
                q_traj.detach().cpu().numpy(), obj_qpos_seq, cfg.collision_activation_m, cfg.collision_margin_m,
                include_hand_obj=True, max_contacts=256,
            )
        else:
            ec = torch.zeros((0, fk.n_v), dtype=torch.float32, device=device)
            er_ = torch.zeros((0,), dtype=torch.float32, device=device)
            contacts_list = [(ec, er_) for _ in range(T)]

        v_curr = torch.zeros((T, fk.n_v), dtype=torch.float32, device=device)
        if T > 1:
            dvs = fk.tangent_diff(q_traj[1:], q_traj[:-1])
            v_curr[1:] = torch.cumsum(dvs, dim=0)

        lb_all, ub_all = _build_trust_region_bounds(bundle, fk, q_traj, cfg, scale=tr_scale)
        dq_all = _solve_coupled_trajectory_qp_gpu(
            H_all, g_all, lb_all, ub_all, w_vel, w_acc, v_curr, contacts_list,
            slack_penalty=cfg.collision_slack_penalty, admm_iters=cfg.admm_iters, rho=cfg.admm_rho,
        )

        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1):
            q_try = fk.apply_tangent_step(q_traj, alpha * dq_all)
            try_obj = _eval_total_traj_objective(
                bundle, fk, q_try, mano_kp_all, wrist_quat_tgt_all, L, w_pos, w_hand, w_vel, w_acc, cfg.wrist_rot_weight
            )
            if cfg.use_collisions:
                try_pens = checker.max_penetration_trajectory(q_try.detach().cpu().numpy(), obj_qpos_seq)
                try_max_pen = float(np.max(try_pens))
                if cur_pens_max > cfg.collision_tol_m:
                    # Allow feasibility-restoring steps even if geometric objective increases
                    if try_max_pen >= cur_pens_max - 1e-5:
                        continue
                else:
                    # Appendix A-B.3: strictly lower objective AND never inject penetration past 0.1 mm!
                    if try_obj >= cur_obj - 1e-7:
                        continue
                    if try_max_pen > max(1e-4, cur_pens_max + 1e-5):
                        continue
                cur_pens_max = try_max_pen
            else:
                if try_obj >= cur_obj - 1e-7:
                    continue
            q_traj = q_try
            cur_obj = try_obj
            accepted = True
            accepted_iters += 1
            break
        if accepted:
            tr_scale = min(tr_scale * 1.15, 1.5)
        else:
            tr_scale *= 0.5
            if tr_scale < 0.05:
                break

    q_np = q_traj.detach().cpu().numpy().astype(np.float64)
    final_pens = checker.max_penetration_trajectory(q_np, obj_qpos_seq)
    stats = {
        "method": cfg.method,
        "num_frames": T,
        "seq_objective": float(seq_obj),
        "final_objective": float(cur_obj),
        "seq_max_penetration_m": float(seq_max_pen),
        "final_max_penetration_m": float(np.max(final_pens)),
        "final_mean_penetration_m": float(np.mean(final_pens)),
        "final_pct_frames_over_2mm": float(100.0 * np.mean(final_pens > 0.002)),
        "whole_traj_accepted_iters": int(accepted_iters),
    }
    return q_np, stats
