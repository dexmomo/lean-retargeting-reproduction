"""Table I Phase 3 ablation mechanisms (Appendix C-G & FlashCHORD reference).

All disabled by default in LeanRetarget; enabled explicitly via config flags:
1. `hand_tracking_rewards`: 3 exponential kernels on wrist pos, wrist rot, finger joint MSE
2. `contact_reward`: FlashCHORD 3 contact-wrench support terms (+10 support, -1 missed, -10 unintended)
   using 512 6D wrench basis directions & 8-edge friction cone (mu=0.1)
3. `voc_curriculum`: FlashCHORD PD wrench + gravity compensation (k_lin=400, d_lin=40, k_ang=400, d_ang=40,
   mass_normalized=True, max_force=200, max_torque=50) stepped along FlashCHORD schedule
"""

from __future__ import annotations

import math

import numpy as np
import torch

from lean_retarget.math_utils import (
    np_quat_apply,
    np_quat_conj,
    quat_angle,
    quat_apply,
    quat_conj,
    quat_mul,
    quat_to_rotvec,
)


def compute_hand_tracking_rewards(
    wrist_pos: torch.Tensor,          # (N, H, 3)
    wrist_pos_ref: torch.Tensor,      # (N, H, 3)
    wrist_quat: torch.Tensor,         # (N, H, 4)
    wrist_quat_ref: torch.Tensor,     # (N, H, 4)
    finger_q: torch.Tensor,           # (N, F_tot)
    finger_q_ref: torch.Tensor,       # (N, F_tot)
    control_dt: float,
    cfg_ab: dict,
) -> torch.Tensor:
    """3 exponential kernels for hand tracking ablation (Appendix C-G)."""
    wp_err = torch.linalg.norm(wrist_pos - wrist_pos_ref, dim=-1).mean(dim=-1)
    wr_err = quat_angle(wrist_quat, wrist_quat_ref).mean(dim=-1)
    fq_mse = torch.mean((finger_q - finger_q_ref) ** 2, dim=-1)
    r_wp = float(cfg_ab.get("hand_w_wrist_pos", 0.5)) * torch.exp(
        -wp_err / float(cfg_ab.get("hand_scale_wrist_pos_m", 0.05))
    )
    r_wr = float(cfg_ab.get("hand_w_wrist_rot", 0.25)) * torch.exp(
        -wr_err / float(cfg_ab.get("hand_scale_wrist_rot_rad", 0.35))
    )
    r_fq = float(cfg_ab.get("hand_w_finger", 0.5)) * torch.exp(
        -fq_mse / (float(cfg_ab.get("hand_scale_finger_rad", 0.25)) ** 2)
    )
    return float(control_dt) * (r_wp + r_wr + r_fq)


class WrenchSupportComputer:
    """FlashCHORD contact-wrench support basis & 3-term reward (matching objectives/contact.py & wrench.py)."""

    def __init__(
        self,
        num_basis: int = 512,
        num_edges: int = 8,
        mu: float = 0.1,
        tolerance: float = 0.1,
        var: float = 0.1,
        w_support: float = 10.0,
        w_missed: float = -1.0,
        w_unintended: float = -10.0,
        seed: int = 0,
        device: str | torch.device = "cuda",
    ) -> None:
        self.num_basis = int(num_basis)
        self.num_edges = int(num_edges)
        self.mu = float(mu)
        self.tolerance = float(tolerance)
        self.var = float(var)
        self.w_support = float(w_support)
        self.w_missed = float(w_missed)
        self.w_unintended = float(w_unintended)
        self.device = torch.device(device)

        rng = np.random.default_rng(seed)
        basis = rng.normal(size=(self.num_basis, 6))
        basis /= np.maximum(np.linalg.norm(basis, axis=1, keepdims=True), 1e-12)
        self.basis = torch.tensor(basis, dtype=torch.float32, device=self.device)  # (K, 6)

        angles = np.linspace(0.0, 2.0 * math.pi, self.num_edges, endpoint=False)
        self.cos_e = torch.tensor(np.cos(angles), dtype=torch.float32, device=self.device)
        self.sin_e = torch.tensor(np.sin(angles), dtype=torch.float32, device=self.device)
        self.active_thresh = 1e-3

    def compute_support_from_contacts(
        self,
        contact_pos_local: torch.Tensor,    # (B, C, 3) contact points relative to object part origin
        contact_normal: torch.Tensor,       # (B, C, 3) unit inward normals on object
        contact_active: torch.Tensor,       # (B, C) bool
        part_radius: float = 0.08,
    ) -> torch.Tensor:
        """Compute wrench-cone support vector s[k] = max_{c, edge} <basis[k], w_{c,edge}>^+ of shape (B, K)."""
        B, C, _ = contact_pos_local.shape
        if C == 0:
            return torch.zeros((B, self.num_basis), dtype=torch.float32, device=self.device)
        rc = max(float(part_radius), 1e-3)
        n = contact_normal / torch.linalg.norm(contact_normal, dim=-1, keepdim=True).clamp_min(1e-8)
        # Build tangent basis (t1, t2) orthogonal to n
        ref = torch.zeros_like(n)
        ref[..., 0] = 1.0
        alt = torch.zeros_like(n)
        alt[..., 1] = 1.0
        use_alt = n[..., 0].abs() > 0.9
        ref = torch.where(use_alt.unsqueeze(-1), alt, ref)
        t1 = torch.cross(n, ref, dim=-1)
        t1 = t1 / torch.linalg.norm(t1, dim=-1, keepdim=True).clamp_min(1e-8)
        t2 = torch.cross(n, t1, dim=-1)

        # Edge forces: (B, C, E, 3) = n + mu * (cos * t1 + sin * t2)
        f_e = (
            n.unsqueeze(2)
            + self.mu * (self.cos_e.view(1, 1, -1, 1) * t1.unsqueeze(2) + self.sin_e.view(1, 1, -1, 1) * t2.unsqueeze(2))
        )
        # Normalize force generators
        f_e = f_e / torch.linalg.norm(f_e, dim=-1, keepdim=True).clamp_min(1e-8)
        tau_e = torch.cross(contact_pos_local.unsqueeze(2).expand_as(f_e), f_e, dim=-1) / rc
        w_e = torch.cat([f_e, tau_e], dim=-1)  # (B, C, E, 6)
        # Dot with basis: (B, C*E, K)
        dots = torch.matmul(w_e.reshape(B, C * self.num_edges, 6), self.basis.T)
        mask = contact_active.unsqueeze(-1).expand(B, C, self.num_edges).reshape(B, C * self.num_edges, 1)
        dots = torch.where(mask, dots, torch.full_like(dots, -1e9))
        return dots.max(dim=1).values.clamp_min(0.0)

    def reward_from_supports(
        self,
        cmd_sup: torch.Tensor,   # (N, H, B, K)
        cur_sup: torch.Tensor,   # (N, H, B, K)
        control_dt: float,
    ) -> torch.Tensor:
        """Exact FlashCHORD contact_wrench_support + missed_contact + unintended_contact."""
        thr = self.active_thresh
        cmd_act = cmd_sup > thr
        cur_act = cur_sup > thr

        # 1. Wrench support match
        both = cmd_act & cur_act
        better = ((1.0 - self.tolerance) * cmd_sup - cur_sup).clamp_min(0.0)
        too_large = (cur_sup - (1.0 + self.tolerance) * cmd_sup).clamp_min(0.0)
        loss = better * better + too_large * too_large
        k_val = torch.where(both, torch.exp(-loss / self.var), torch.zeros_like(loss))
        cmd_cnt = cmd_act.float().sum(dim=-1)  # (N, H, B)
        b_match = k_val.sum(dim=-1) / cmd_cnt.clamp_min(1e-6)
        b_act = cmd_cnt > 0
        h_match = (b_match * b_act.float()).sum(dim=-1) / b_act.float().sum(dim=-1).clamp_min(1e-6)
        h_act = b_act.any(dim=-1)
        r_sup = (h_match * h_act.float()).sum(dim=-1) / h_act.float().sum(dim=-1).clamp_min(1e-6)

        # 2. Missed contact penalty
        missed = (cmd_act & (~cur_act)).float().sum(dim=-1) / cmd_cnt.clamp_min(1e-6)
        h_miss = (missed * b_act.float()).sum(dim=-1) / b_act.float().sum(dim=-1).clamp_min(1e-6)
        r_miss = (h_miss * h_act.float()).sum(dim=-1) / h_act.float().sum(dim=-1).clamp_min(1e-6)

        # 3. Unintended contact penalty (summed over hands, binary + continuous)
        cmd_b_any = cmd_act.any(dim=-1)  # (N, H, B)
        cur_b_any = cur_act.any(dim=-1)
        inactive = ~cmd_b_any
        unint_bin = (inactive & cur_b_any).float().mean(dim=-1)  # (N, H)
        sup_sq_mean = (cur_sup.clamp_min(0.0) ** 2).mean(dim=-1)  # (N, H, B)
        unint_cont = (sup_sq_mean * inactive.float()).sum(dim=-1) / inactive.float().sum(dim=-1).clamp_min(1e-6)
        r_unint = (unint_bin + unint_cont).sum(dim=-1)

        total = self.w_support * r_sup + self.w_missed * r_miss + self.w_unintended * r_unint
        return float(control_dt) * total


def precompute_demo_contact_supports(
    demo_rs: dict,
    part_points_local: list[np.ndarray],
    active_sides: list[str],
    computer: WrenchSupportComputer,
    dist_threshold_m: float = 0.015,
) -> torch.Tensor:
    """Precompute distance-thresholded human contact wrench supports of shape (T, H, B, K)."""
    T = len(demo_rs["time_s"])
    H = len(active_sides)
    B = len(part_points_local)
    K = computer.num_basis
    out = torch.zeros((T, H, B, K), dtype=torch.float32, device=computer.device)

    for hi, side in enumerate(active_sides):
        # Use all 21 MANO keypoints (wrist + finger joints + 5 pad-arc tips) so palm/proximal grasps match sim!
        kp = demo_rs["mano_joints"][side].copy()
        kp[:, 16:21] = demo_rs["mano_tips"][side]
        for bi, pts_l in enumerate(part_points_local):
            p_obj = demo_rs["part_pos"][:, bi]  # (T, 3)
            q_obj = demo_rs["part_quat"][:, bi]  # (T, 4)
            q_obj_inv = np_quat_conj(q_obj)
            # Object surface points in world frame: (T, M, 3)
            pts_w = np_quat_apply(q_obj[:, None, :], pts_l[None, :, :]) + p_obj[:, None, :]
            # Pairwise distance between all 21 hand keypoints and object surface points
            dists = np.linalg.norm(kp[:, :, None, :] - pts_w[:, None, :, :], axis=-1)  # (T, 21, M)
            min_idx = np.argmin(dists, axis=-1)  # (T, 21)
            min_d = np.take_along_axis(dists, min_idx[:, :, None], axis=-1)[..., 0]  # (T, 21)
            active = min_d < dist_threshold_m
            # Express contact point & inward normal in object PART LOCAL frame (rotation-invariant!)
            cp_local = np.zeros((T, 21, 3), dtype=np.float32)
            cn_local = np.zeros((T, 21, 3), dtype=np.float32)
            for t in range(T):
                qi = q_obj_inv[t]
                for fi in range(21):
                    pt_w = pts_w[t, min_idx[t, fi]]
                    cp_local[t, fi] = np_quat_apply(qi, pt_w - p_obj[t]).astype(np.float32)
                    # Vector from hand keypoint into object surface (approx inward surface normal when touching)
                    dvec = pt_w - kp[t, fi]
                    n = np.linalg.norm(dvec)
                    if n < 1e-5:
                        dvec = p_obj[t] - pt_w
                        n = np.linalg.norm(dvec)
                    cn_local[t, fi] = np_quat_apply(qi, dvec / max(n, 1e-6)).astype(np.float32)
            sup = computer.compute_support_from_contacts(
                torch.tensor(cp_local, device=computer.device),
                torch.tensor(cn_local, device=computer.device),
                torch.tensor(active, device=computer.device),
            )
            out[:, hi, bi] = sup
    return out


class VOCCurriculum:
    """FlashCHORD Virtual Object Controller (VOC) stepped schedule (object_control.py)."""

    def __init__(self, cfg_ab: dict) -> None:
        self.enabled = bool(cfg_ab.get("voc_curriculum", False))
        self.k_lin = float(cfg_ab.get("voc_k_lin", 400.0))
        self.d_lin = float(cfg_ab.get("voc_d_lin", 40.0))
        self.k_ang = float(cfg_ab.get("voc_k_ang", 400.0))
        self.d_ang = float(cfg_ab.get("voc_d_ang", 40.0))
        self.max_force = float(cfg_ab.get("voc_max_force", 200.0))
        self.max_torque = float(cfg_ab.get("voc_max_torque", 50.0))
        self.scales = [float(x) for x in cfg_ab.get("voc_scales", [1.0, 0.75, 0.5, 0.25, 0.1, 0.05, 0.025, 0.01, 0.0])]
        self.stage_iters = max(1, int(cfg_ab.get("voc_stage_iters", 500)))

    def scale_at_iter(self, iteration: int) -> float:
        if not self.enabled:
            return 0.0
        idx = min(iteration // self.stage_iters, len(self.scales) - 1)
        return self.scales[idx]

    def compute_wrench(
        self,
        pos: torch.Tensor,         # (N, R, 3)
        quat: torch.Tensor,        # (N, R, 4) wxyz
        lin_vel: torch.Tensor,     # (N, R, 3)
        ang_vel: torch.Tensor,     # (N, R, 3) world angular vel
        tgt_pos: torch.Tensor,     # (N, R, 3)
        tgt_quat: torch.Tensor,    # (N, R, 4) wxyz
        mass: torch.Tensor,        # (1, R) or (N, R)
        inertia_eff: torch.Tensor, # (1, R) or (N, R)
        scale: float,
        gravity: float = 9.81,
        tgt_lin_vel: torch.Tensor | None = None,
        tgt_ang_vel: torch.Tensor | None = None,
        com_offset_w: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute clamped PD + gravity compensation wrench (world force, world torque at COM)."""
        if scale <= 0.0:
            z = torch.zeros_like(pos)
            return z, z
        v_err = lin_vel if tgt_lin_vel is None else (lin_vel - tgt_lin_vel)
        w_err = ang_vel if tgt_ang_vel is None else (ang_vel - tgt_ang_vel)
        force_pd = mass.unsqueeze(-1) * (self.k_lin * (tgt_pos - pos) - self.d_lin * v_err)
        force = force_pd.clone()
        force[..., 2] = force[..., 2] + mass * gravity
        # Shortest-arc orientation error in world frame
        q_err = quat_mul(tgt_quat, quat_conj(quat))
        rotvec = quat_to_rotvec(q_err)
        torque = inertia_eff.unsqueeze(-1) * (self.k_ang * rotvec - self.d_ang * w_err)
        # Compensate COM lever arm for PD force applied conceptually at body origin (gravity acts at COM)
        if com_offset_w is not None:
            torque = torque + torch.cross(-com_offset_w, force_pd, dim=-1)
        force = (scale * force).clamp(-self.max_force, self.max_force)
        torque = (scale * torque).clamp(-self.max_torque, self.max_torque)
        return force, torque
