"""Table I Phase 1 ablation retargeters and Appendix A-A.4 weight-jump analyzer.

Implements:
- FlashCHORD [30]: keypoint tracking WITHOUT collision constraints (handled via method="flashchord")
- ReGrind [5]: per-frame Delaunay interaction mesh (equal edge weights) + collision constraints
- TopoRetarget [24]: per-frame Delaunay interaction mesh (distance weights exp(-kappa * d)) + collision constraints
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import Delaunay

from lean_retarget.kinematic.collision import CollisionChecker
from lean_retarget.kinematic.sqp_solver import (
    SQPConfig,
    _build_temporal_weights,
    _build_trust_region_bounds,
    _solve_frame_qp_admm,
    build_initial_robot_q0,
)
from lean_retarget.math_utils import np_quat_apply
from lean_retarget.robot_model import BatchedRobotKinematics
from lean_retarget.task_io import TaskBundle


def _build_interaction_mesh_internal(
    hand_pts: np.ndarray,
    obj_pts: np.ndarray,
    mode: str = "regrind",
    kappa: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[frozenset[int]]]:
    """Build Delaunay interaction mesh over (21 hand keypoints + obj_pts) and record neighbor sets."""
    H = hand_pts.shape[0]
    verts = np.concatenate([hand_pts, obj_pts], axis=0)
    N = verts.shape[0]
    adj = np.zeros((N, N), dtype=np.float64)
    nbrs: list[set[int]] = [set() for _ in range(H)]
    try:
        tri = Delaunay(verts)
        for simplex in tri.simplices:
            for i in range(4):
                u = int(simplex[i])
                for j in range(i + 1, 4):
                    v = int(simplex[j])
                    if mode == "regrind":
                        w = 1.0
                    else:
                        d = float(np.linalg.norm(verts[u] - verts[v]))
                        w = float(np.exp(-kappa * d))
                    adj[u, v] = max(adj[u, v], w)
                    adj[v, u] = max(adj[v, u], w)
                    if u < H:
                        nbrs[u].add(v)
                    if v < H:
                        nbrs[v].add(u)
    except Exception:
        dists = np.linalg.norm(verts[:, None, :] - verts[None, :, :], axis=-1)
        np.fill_diagonal(dists, np.inf)
        for i in range(N):
            nn = np.argsort(dists[i])[:6]
            for j in nn:
                j_i = int(j)
                w = 1.0 if mode == "regrind" else float(np.exp(-kappa * dists[i, j_i]))
                adj[i, j_i] = w
                adj[j_i, i] = w
                if i < H:
                    nbrs[i].add(j_i)
                if j_i < H:
                    nbrs[j_i].add(i)

    row_sum = adj.sum(axis=1, keepdims=True)
    W = np.where(row_sum > 1e-12, adj / np.maximum(row_sum, 1e-12), 0.0)
    W_HH = W[:H, :H]
    W_OH = W[H:, :H]
    alpha = W[:H, H:].sum(axis=1)
    return W_HH, W_OH, alpha, [frozenset(s) for s in nbrs]


def build_interaction_mesh_weights(
    hand_pts: np.ndarray,
    obj_pts: np.ndarray,
    mode: str = "regrind",
    kappa: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build Delaunay interaction mesh over (21 hand keypoints + obj_pts)."""
    W_HH, W_OH, alpha, _ = _build_interaction_mesh_internal(hand_pts, obj_pts, mode=mode, kappa=kappa)
    return W_HH, W_OH, alpha


def analyze_interaction_mesh_weight_jumps(
    bundle: TaskBundle,
    demo_rs: dict,
    mode: str = "regrind",
    kappa: float = 15.0,
) -> dict:
    """Reproduce Appendix A-A.4 diagnostic measuring abrupt alpha_i jumps and exact Delaunay neighbor changes."""
    T = len(demo_rs["time_s"])
    dt = float(demo_rs["dt"])
    tip_idx = [16, 17, 18, 19, 20]
    obj_local = [bundle.parts[p].sample_points_local[:100] for p in bundle.part_order]

    jump_count = 0
    neighbor_change_count = 0
    total_stable_steps = 0
    max_jump = 0.0

    for side in bundle.active_sides:
        prev_alpha = None
        prev_dist = None
        prev_nbrs = None
        for t in range(T):
            kp = demo_rs["mano_joints"][side][t].copy()
            kp[16:21] = demo_rs["mano_tips"][side][t]
            obj_w_list = []
            for pi, pts_l in enumerate(obj_local):
                pos = demo_rs["part_pos"][t, pi]
                quat = demo_rs["part_quat"][t, pi]
                obj_w_list.append(np_quat_apply(quat[None, :], pts_l) + pos[None, :])
            obj_w = np.concatenate(obj_w_list, axis=0)
            _, _, alpha, nbrs = _build_interaction_mesh_internal(kp, obj_w, mode=mode, kappa=kappa)
            d_min = np.min(np.linalg.norm(kp[tip_idx, None, :] - obj_w[None, :, :], axis=-1), axis=1)
            if prev_alpha is not None and prev_nbrs is not None:
                for k_i, ti in enumerate(tip_idx):
                    if abs(d_min[k_i] - prev_dist[k_i]) < 0.001:
                        total_stable_steps += 1
                        if nbrs[ti] != prev_nbrs[ti]:
                            neighbor_change_count += 1
                        da = abs(alpha[ti] - prev_alpha[ti])
                        if da >= 0.05:
                            jump_count += 1
                        if da > max_jump:
                            max_jump = da
            prev_alpha = alpha
            prev_dist = d_min
            prev_nbrs = nbrs

    duration_s = max(T * dt, 1e-6)
    n_tips = 5 * len(bundle.active_sides)
    return {
        "mode": mode,
        "total_stable_tip_steps": int(total_stable_steps),
        "neighbor_change_rate": float(neighbor_change_count / max(total_stable_steps, 1)),
        "jumps_ge_0.05_per_s_per_tip": float(jump_count / (duration_s * n_tips)),
        "max_alpha_jump": float(max_jump),
    }


def solve_interaction_mesh_baseline(
    bundle: TaskBundle,
    demo_rs: dict,
    fk: BatchedRobotKinematics,
    checker: CollisionChecker,
    cfg_p1: dict,
    mode: str = "regrind",
    kappa: float = 15.0,
) -> tuple[np.ndarray, dict]:
    """Solve Phase 1 using per-frame Delaunay interaction mesh (ReGrind / TopoRetarget) with guarded SQP + projection."""
    device = fk.device
    cfg = SQPConfig(
        method=mode,
        use_collisions=True,
        vel_weight=float(cfg_p1.get("vel_weight", 0.004)),
        wrist_vel_weight=float(cfg_p1.get("wrist_vel_weight", 0.002)),
        acc_weight=float(cfg_p1.get("acc_weight", 0.015)),
        collision_activation_m=float(cfg_p1.get("collision_activation_m", 0.006)),
        collision_margin_m=float(cfg_p1.get("collision_margin_m", 0.0005)),
        collision_slack_penalty=float(cfg_p1.get("collision_slack_penalty", 5000.0)),
        collision_tol_m=float(cfg_p1.get("collision_tol_m", 0.0015)),
        first_frame_iters_stage1=int(cfg_p1.get("first_frame_iters_stage1", 20)),
        first_frame_iters_stage2=int(cfg_p1.get("first_frame_iters_stage2", 25)),
        seq_extra_iters=int(cfg_p1.get("seq_extra_iters", 2)),
        seq_projection_iters=int(cfg_p1.get("seq_projection_iters", 10)),
        trust_region_joint_rad=float(cfg_p1.get("trust_region_joint_rad", 0.15)),
        trust_region_wrist_pos_m=float(cfg_p1.get("trust_region_wrist_pos_m", 0.03)),
        trust_region_wrist_rot_rad=float(cfg_p1.get("trust_region_wrist_rot_rad", 0.25)),
        admm_iters=int(cfg_p1.get("admm_iters", 80)),
        admm_rho=float(cfg_p1.get("admm_rho", 1.0)),
    )
    T = len(demo_rs["time_s"])
    dt = float(demo_rs["dt"])
    w_vel, _ = _build_temporal_weights(bundle, cfg, dt, device=device)

    obj_local = [bundle.parts[p].sample_points_local[:100] for p in bundle.part_order]
    obj_qpos_seq = demo_rs["obj_qpos_seq"]
    q_cur = torch.tensor(build_initial_robot_q0(bundle, demo_rs, fk), dtype=torch.float32, device=device)
    q_traj = torch.empty((T, fk.n_q), dtype=torch.float32, device=device)

    for t in range(T):
        obj_w_list = []
        for pi, pts_l in enumerate(obj_local):
            pos = demo_rs["part_pos"][t, pi]
            quat = demo_rs["part_quat"][t, pi]
            obj_w_list.append(np_quat_apply(quat[None, :], pts_l) + pos[None, :])
        obj_w = np.concatenate(obj_w_list, axis=0)

        M_mats: dict[str, torch.Tensor] = {}
        mkp_t: dict[str, torch.Tensor] = {}
        for side in bundle.active_sides:
            kp = demo_rs["mano_joints"][side][t].copy()
            kp[16:21] = demo_rs["mano_tips"][side][t]
            W_HH, W_OH, _ = build_interaction_mesh_weights(kp, obj_w, mode=mode, kappa=kappa)
            I_W = np.eye(21) - W_HH
            M = I_W.T @ I_W + W_OH.T @ W_OH
            M_mats[side] = torch.tensor(M, dtype=torch.float32, device=device)
            mkp_t[side] = torch.tensor(kp, dtype=torch.float32, device=device)

        q_prev = q_cur.clone()
        n_steps = (cfg.first_frame_iters_stage2 if t == 0 else max(1, cfg.seq_extra_iters))
        max_sub = n_steps + cfg.seq_projection_iters
        for s_idx in range(max_sub):
            kp_p, kp_j, _, _ = fk.compute_points_and_jacobians(q_cur)
            g = torch.zeros(fk.n_v, dtype=torch.float32, device=device)
            H = torch.zeros((fk.n_v, fk.n_v), dtype=torch.float32, device=device)
            for side in bundle.active_sides:
                E = kp_p[side] - mkp_t[side]
                M = M_mats[side]
                ME = M @ E
                J = kp_j[side]
                g = g + 2.0 * torch.einsum("kcv,kc->v", J, ME)
                for c in range(3):
                    Jc = J[:, c, :]
                    H = H + 2.0 * (Jc.T @ M @ Jc)
            if t > 0:
                dv = fk.tangent_diff(q_cur, q_prev)
                g = g + 2.0 * w_vel * dv
                H = H + torch.diag(2.0 * w_vel)
            lb, ub = _build_trust_region_bounds(bundle, fk, q_cur, cfg, scale=0.8)
            C, rhs, max_pen = checker.contact_constraints_tensor(
                q_cur, obj_qpos_seq[t], cfg.collision_activation_m, cfg.collision_margin_m,
                include_hand_obj=True, max_contacts=256,
            )
            if s_idx >= n_steps and max_pen <= cfg.collision_tol_m:
                break
            if s_idx >= n_steps and max_pen > cfg.collision_tol_m:
                H_use = 0.05 * H + 0.005 * torch.eye(fk.n_v, device=device)
                g_use = 0.05 * g
                dq = _solve_frame_qp_admm(H_use, g_use, lb, ub, C, rhs, 50000.0, cfg.admm_iters, cfg.admm_rho)
            else:
                dq = _solve_frame_qp_admm(H, g, lb, ub, C, rhs, cfg.collision_slack_penalty, cfg.admm_iters, cfg.admm_rho)
            for alpha in (1.0, 0.5, 0.25):
                q_try = fk.apply_tangent_step(q_cur, alpha * dq)
                full_try = obj_qpos_seq[t].copy()
                full_try[bundle.robot_qpos_indices] = q_try.detach().cpu().numpy()
                pen_try = checker.max_penetration(full_try, include_hand_obj=True)
                if s_idx < n_steps:
                    if pen_try <= max(cfg.collision_tol_m, max_pen + 0.0005):
                        q_cur = q_try
                        break
                else:
                    if pen_try <= cfg.collision_tol_m or pen_try < max_pen - 1e-6:
                        q_cur = q_try
                        break
        q_traj[t] = q_cur

    q_np = q_traj.detach().cpu().numpy().astype(np.float64)
    pens = checker.max_penetration_trajectory(q_np, obj_qpos_seq)
    return q_np, {
        "method": mode,
        "num_frames": T,
        "final_max_penetration_m": float(np.max(pens)),
        "final_mean_penetration_m": float(np.mean(pens)),
        "final_pct_frames_over_2mm": float(100.0 * np.mean(pens > 0.002)),
    }
