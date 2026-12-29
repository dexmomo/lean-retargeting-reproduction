"""Eq. (9) Object-centric reward for LeanRetarget (Appendix C-C).

"With several objects, the position, orientation, and velocity kernels are
evaluated per object and averaged."
"""

from __future__ import annotations

import torch


def compute_object_centric_reward(
    obj_surface_dist_per_obj: torch.Tensor,   # (N, N_obj) mean surface-point dist per object (m)
    obj_rot_err_per_obj: torch.Tensor,        # (N, N_obj) mean part rotation angle error per object (rad)
    obj_joint_err: torch.Tensor,              # (N,) mean abs hinge error (rad); 0 if no hinges
    obj_lin_vel_sq_per_obj: torch.Tensor,     # (N, N_obj) squared linear velocity error per object
    obj_ang_vel_sq_per_obj: torch.Tensor,     # (N, N_obj) squared angular velocity error per object
    cmd_accel_norm_sq: torch.Tensor,          # (N,) (1/d_u) * ||S_s^-1 Delta^2 a_t||^2
    terminated_fail: torch.Tensor,            # (N,) bool
    control_dt: float,
    cfg_rew: dict,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Evaluate Eq. (9) with per-object kernels averaged across objects."""
    r_pos = torch.exp(-obj_surface_dist_per_obj / float(cfg_rew["scale_pos_m"])).mean(dim=-1)
    r_rot = torch.exp(-obj_rot_err_per_obj / float(cfg_rew["scale_rot_rad"])).mean(dim=-1)
    r_art = torch.exp(-obj_joint_err / float(cfg_rew["scale_art_rad"]))
    r_vlin = torch.exp(-obj_lin_vel_sq_per_obj / (float(cfg_rew["scale_lin_vel_m_s"]) ** 2)).mean(dim=-1)
    r_vang = torch.exp(-obj_ang_vel_sq_per_obj / (float(cfg_rew["scale_ang_vel_rad_s"]) ** 2)).mean(dim=-1)

    c_surv = float(cfg_rew["survival_c"])
    lam_s = float(cfg_rew["smoothness_lambda"])
    fail_pen = float(cfg_rew["failure_penalty"])

    tracking = (
        float(cfg_rew["w_pos"]) * r_pos
        + float(cfg_rew["w_rot"]) * r_rot
        + float(cfg_rew["w_art"]) * r_art
        + float(cfg_rew["w_lin_vel"]) * r_vlin
        + float(cfg_rew["w_ang_vel"]) * r_vang
    )
    step_r = float(control_dt) * (tracking + c_surv - lam_s * cmd_accel_norm_sq)
    step_r = step_r - fail_pen * terminated_fail.float()

    terms = {
        "r_pos": r_pos.mean(),
        "r_rot": r_rot.mean(),
        "r_art": r_art.mean(),
        "r_vlin": r_vlin.mean(),
        "r_vang": r_vang.mean(),
        "r_smooth": (-lam_s * cmd_accel_norm_sq).mean(),
    }
    return step_r, terms
