"""Phase 2 Action Retargeting entry point + Table II tracking error benchmark."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from lean_retarget.action.ilqr import optimize_hand_ilqr
from lean_retarget.action.inverse_dynamics import compute_inverse_dynamics_init
from lean_retarget.action.servo_dynamics import (
    make_collision_disabled_model,
    rollout_command_sequence,
)
from lean_retarget.math_utils import np_quat_angle
from lean_retarget.robot_model import BatchedRobotKinematics
from lean_retarget.task_io import TaskBundle


def evaluate_command_tracking_error(
    model,
    bundle: TaskBundle,
    fk: BatchedRobotKinematics,
    q_ref: np.ndarray,
    v_ref: np.ndarray,
    u_seq: np.ndarray,
    control_dt: float,
) -> dict[str, float]:
    """Measure fingertip & wrist tracking errors of rolling out `u_seq` from frame-0 rest (Table II & h2r-bench)."""
    v0 = np.zeros_like(v_ref[0])
    q_sim, _ = rollout_command_sequence(model, bundle, q_ref[0], v0, u_seq, control_dt)
    with torch.no_grad():
        kp_sim, _, wq_sim, _ = fk.compute_points_and_jacobians(
            torch.tensor(q_sim[1:], dtype=torch.float32, device=fk.device)
        )
        kp_ref, _, wq_ref, _ = fk.compute_points_and_jacobians(
            torch.tensor(q_ref[1:], dtype=torch.float32, device=fk.device)
        )

    tip_errs = []
    wrist_pos_errs = []
    wrist_rot_errs = []
    for side in bundle.active_sides:
        ks = kp_sim[side].cpu().numpy()
        kr = kp_ref[side].cpu().numpy()
        te = np.linalg.norm(ks[:, 16:21] - kr[:, 16:21], axis=-1)  # (T-1, 5)
        tip_errs.append(te)
        we = np.linalg.norm(ks[:, 0] - kr[:, 0], axis=-1)  # (T-1,)
        wrist_pos_errs.append(we)
        wqs = wq_sim[side].cpu().numpy()
        wqr = wq_ref[side].cpu().numpy()
        wre = np_quat_angle(wqs, wqr)  # rad
        wrist_rot_errs.append(wre)

    all_tip = np.concatenate(tip_errs, axis=1) * 1000.0  # mm
    all_wp = np.concatenate(wrist_pos_errs, axis=0) * 1000.0  # mm
    all_wr = np.rad2deg(np.concatenate(wrist_rot_errs, axis=0))  # deg
    return {
        "fingertip_mean_mm": float(np.mean(all_tip)),
        "fingertip_max_mm": float(np.max(all_tip)),
        "wrist_pos_mean_mm": float(np.mean(all_wp)),
        "wrist_rot_mean_deg": float(np.mean(all_wr)),
    }


def run_phase2(
    bundle: TaskBundle,
    kin_ref_path: str | Path,
    cfg: dict,
    out_dir: str | Path,
) -> dict:
    """Run Phase 2 Action Retargeting (ID init + box-constrained iLQR) and log Table II."""
    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cfg_p2 = cfg["phase2"]
    device = str(cfg.get("device", "cuda"))
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    kin = np.load(kin_ref_path)
    q_ref = np.asarray(kin["q_ref_30"], dtype=np.float64)
    v_ref = np.asarray(kin["v_ref_30"], dtype=np.float64)
    control_dt = float(kin["dt_30"])
    T = q_ref.shape[0]

    disable_coll = bool(cfg_p2.get("disable_collisions", True))
    if not disable_coll:
        raise NotImplementedError(
            "phase2.disable_collisions=false is not supported: Appendix B optimizes free-space robot dynamics only."
        )
    model_nocoll = make_collision_disabled_model(bundle)
    fk = BatchedRobotKinematics(bundle, device=device)

    # 1. Inverse-dynamics feedforward initialization
    u_id = compute_inverse_dynamics_init(model_nocoll, bundle, q_ref, v_ref, control_dt)

    # 2. Whole-trajectory box-constrained iLQR (block-wise per active hand)
    u_ilqr = u_id.copy()
    hand_stats = {}
    for side in bundle.active_sides:
        hs = bundle.hands[side]
        jnames = list(hs.arm_joints) + list(hs.finger_joints)
        q_cols = []
        for jn in jnames:
            sq, eq = bundle.joint_layout_q[jn]
            q_cols.extend(range(sq, eq))
        u_opt_block, h_st = optimize_hand_ilqr(
            model_nocoll, bundle, side, q_ref, v_ref, u_ilqr, control_dt, cfg_p2
        )
        u_ilqr[:, np.asarray(q_cols, dtype=int)] = u_opt_block
        hand_stats[side] = h_st

    # Table II diagnostics
    table2 = {
        "q_ref_t": evaluate_command_tracking_error(model_nocoll, bundle, fk, q_ref, v_ref, q_ref[:-1], control_dt),
        "q_ref_t_plus_1": evaluate_command_tracking_error(model_nocoll, bundle, fk, q_ref, v_ref, q_ref[1:], control_dt),
        "inverse_dynamics": evaluate_command_tracking_error(model_nocoll, bundle, fk, q_ref, v_ref, u_id, control_dt),
        "id_plus_ilqr": evaluate_command_tracking_error(model_nocoll, bundle, fk, q_ref, v_ref, u_ilqr, control_dt),
    }

    wall_s = time.perf_counter() - t0
    stats = {
        "num_frames": T,
        "control_dt": control_dt,
        "wall_time_s": float(wall_s),
        "hand_stats": hand_stats,
        "table2": table2,
    }

    np.savez_compressed(
        out_path / "action_ref.npz",
        a_ref=u_ilqr,
        u_id=u_id,
        q_ref_30=q_ref,
        v_ref_30=v_ref,
        dt_30=np.array(control_dt, dtype=np.float64),
    )
    with (out_path / "action_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats
