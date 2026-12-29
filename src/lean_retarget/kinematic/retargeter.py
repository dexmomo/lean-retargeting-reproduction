"""Phase 1 Kinematic Retargeting entry point."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from lean_retarget.kinematic.baselines import solve_interaction_mesh_baseline
from lean_retarget.kinematic.collision import CollisionChecker
from lean_retarget.kinematic.sqp_solver import solve_lean_kinematic_sqp
from lean_retarget.math_utils import (
    np_ang_vel_body_from_quats,
    np_quat_continuous_sign,
    np_resample_linear,
    np_resample_quat,
)
from lean_retarget.robot_model import BatchedRobotKinematics
from lean_retarget.task_io import TaskBundle


def compute_robot_velocities(bundle: TaskBundle, q_seq: np.ndarray, dt: float) -> np.ndarray:
    """Compute tangent-space velocities (T, n_v) matching MuJoCo free-joint body-frame omega."""
    T = q_seq.shape[0]
    v = np.zeros((T, bundle.robot_v_dim), dtype=np.float64)
    if T < 2:
        return v
    for jn, jc in zip(bundle.joint_names, bundle.joint_controls):
        sq, _ = bundle.joint_layout_q[jn]
        sv, _ = bundle.joint_layout_v[jn]
        if jc == "pose":
            pos = q_seq[:, sq : sq + 3]
            quat = np_quat_continuous_sign(q_seq[:, sq + 3 : sq + 7])
            dp = np.diff(pos, axis=0) / dt
            v[0, sv : sv + 3] = dp[0]
            v[-1, sv : sv + 3] = dp[-1]
            if T > 2:
                v[1:-1, sv : sv + 3] = 0.5 * (dp[:-1] + dp[1:])
            v[:, sv + 3 : sv + 6] = np_ang_vel_body_from_quats(quat, dt)
        else:
            dq = np.diff(q_seq[:, sq]) / dt
            v[0, sv] = dq[0]
            v[-1, sv] = dq[-1]
            if T > 2:
                v[1:-1, sv] = 0.5 * (dq[:-1] + dq[1:])
    return v


def run_phase1(bundle: TaskBundle, cfg: dict, out_dir: str | Path) -> dict:
    """Run Phase 1 Kinematic Retargeting and save `kin_ref.npz`."""
    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cfg_p1 = cfg["phase1"]
    method = str(cfg_p1.get("method", "lean")).lower()
    device = str(cfg.get("device", "cuda"))
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    resample_hz = float(cfg_p1.get("resample_hz", 120.0))
    output_hz = float(cfg_p1.get("output_hz", 30.0))
    stride = max(1, int(round(resample_hz / output_hz)))

    demo_120 = bundle.resample_reference(resample_hz)
    fk = BatchedRobotKinematics(bundle, device=device)
    checker = CollisionChecker(bundle, fk)

    if method in ("lean", "flashchord"):
        q_120, stats = solve_lean_kinematic_sqp(bundle, demo_120, fk, checker, cfg_p1)
    elif method == "regrind":
        q_120, stats = solve_interaction_mesh_baseline(bundle, demo_120, fk, checker, cfg_p1, mode="regrind")
    elif method == "toporetarget":
        q_120, stats = solve_interaction_mesh_baseline(bundle, demo_120, fk, checker, cfg_p1, mode="toporetarget")
    else:
        raise ValueError(f"Unknown phase1 method: {method!r}")

    for jn, jc in zip(bundle.joint_names, bundle.joint_controls):
        if jc == "pose":
            sq, _ = bundle.joint_layout_q[jn]
            q_120[:, sq + 3 : sq + 7] = np_quat_continuous_sign(q_120[:, sq + 3 : sq + 7])

    demo_30 = bundle.resample_reference(output_hz)
    n_30 = len(demo_30["time_s"])
    ratio = resample_hz / max(output_hz, 1e-6)
    if abs(ratio - stride) < 1e-6:
        idx_30 = np.minimum(np.arange(n_30) * stride, len(q_120) - 1)
        q_30 = q_120[idx_30].copy()
    else:
        src_t = demo_120["time_s"]
        dst_t = demo_30["time_s"]
        q_30 = np_resample_linear(q_120, src_t, dst_t)
        for jn, jc in zip(bundle.joint_names, bundle.joint_controls):
            if jc == "pose":
                sq, _ = bundle.joint_layout_q[jn]
                q_30[:, sq + 3 : sq + 7] = np_resample_quat(q_120[:, sq + 3 : sq + 7], src_t, dst_t)
    v_30 = compute_robot_velocities(bundle, q_30, float(demo_30["dt"]))
    v_120 = compute_robot_velocities(bundle, q_120, float(demo_120["dt"]))

    with torch.no_grad():
        kp_p, _, wq_p, _ = fk.compute_points_and_jacobians(torch.tensor(q_30, dtype=torch.float32, device=device))
    tip_errs = []
    wrist_errs = []
    save_dict = {
        "time_120": demo_120["time_s"],
        "q_ref_120": q_120,
        "v_ref_120": v_120,
        "time_30": demo_30["time_s"],
        "q_ref_30": q_30,
        "v_ref_30": v_30,
        "dt_30": np.array(demo_30["dt"], dtype=np.float64),
        "method": np.array(method),
    }
    for side in bundle.active_sides:
        kp_np = kp_p[side].cpu().numpy()
        save_dict[f"{side}_tip_pos_30"] = kp_np[:, 16:21]
        save_dict[f"{side}_wrist_pos_30"] = kp_np[:, 0]
        save_dict[f"{side}_wrist_quat_30"] = np_quat_continuous_sign(wq_p[side].cpu().numpy().astype(np.float64))
        tip_errs.append(np.linalg.norm(kp_np[:, 16:21] - demo_30["mano_tips"][side], axis=-1).mean())
        wrist_errs.append(np.linalg.norm(kp_np[:, 0] - demo_30["mano_joints"][side][:, 0], axis=-1).mean())

    wall_s = time.perf_counter() - t0
    stats["wall_time_s"] = float(wall_s)
    stats["mean_tip_error_vs_mano_mm"] = float(1000.0 * np.mean(tip_errs))
    stats["mean_wrist_error_vs_mano_mm"] = float(1000.0 * np.mean(wrist_errs))

    np.savez_compressed(out_path / "kin_ref.npz", **save_dict)
    with (out_path / "kin_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats
