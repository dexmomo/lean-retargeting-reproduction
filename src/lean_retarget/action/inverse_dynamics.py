"""Closed-form inverse-dynamics feedforward initialization (Appendix B-B.1)."""

from __future__ import annotations

import mujoco
import numpy as np

from lean_retarget.math_utils import (
    np_quat_apply,
    np_quat_conj,
    np_quat_mul,
    np_quat_normalize,
    np_quat_to_rotvec,
    np_rotvec_to_quat,
    np_slerp,
)
from lean_retarget.task_io import TaskBundle


def compute_inverse_dynamics_init(
    model: mujoco.MjModel,
    bundle: TaskBundle,
    q_ref: np.ndarray,
    v_ref: np.ndarray,
    control_dt: float,
) -> np.ndarray:
    """Compute closed-form ID feedforward commands u_id (T-1, n_q) from (q_ref, v_ref)."""
    T = q_ref.shape[0]
    u_id = np.empty((T - 1, bundle.robot_q_dim), dtype=np.float64)
    data = mujoco.MjData(model)

    # Map joint_name -> actuator_id (strictly joint-transmission actuators only!)
    act_by_joint: dict[str, int] = {}
    for aid in range(model.nu):
        if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            continue
        jid = int(model.actuator_trnid[aid, 0])
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if jn:
            act_by_joint[jn] = aid

    for t in range(T - 1):
        # Midpoint state & finite-difference acceleration (Appendix B-B.1)
        # Match h2r-bench & Phase 3 frame-0 rest state (v0 = 0)
        v_t_eff = np.zeros_like(v_ref[0]) if t == 0 else v_ref[t]
        q_mid = np.empty(bundle.robot_q_dim, dtype=np.float64)
        for jn, jc in zip(bundle.joint_names, bundle.joint_controls):
            sq, _ = bundle.joint_layout_q[jn]
            if jc == "pose":
                q_mid[sq : sq + 3] = 0.5 * (q_ref[t, sq : sq + 3] + q_ref[t + 1, sq : sq + 3])
                q_mid[sq + 3 : sq + 7] = np_slerp(
                    q_ref[t, sq + 3 : sq + 7], q_ref[t + 1, sq + 3 : sq + 7], 0.5
                )
            else:
                q_mid[sq] = 0.5 * (q_ref[t, sq] + q_ref[t + 1, sq])

        v_mid = 0.5 * (v_t_eff + v_ref[t + 1])
        a_mid = (v_ref[t + 1] - v_t_eff) / control_dt

        data.qpos[:] = model.qpos0
        data.qvel[:] = 0.0
        data.qacc[:] = 0.0
        data.xfrc_applied[:] = 0.0
        data.qpos[bundle.robot_qpos_indices] = q_mid
        data.qvel[bundle.robot_qvel_indices] = v_mid
        data.qacc[bundle.robot_qvel_indices] = a_mid
        mujoco.mj_inverse(model, data)

        u_t = q_mid.copy()
        # Invert position actuators (accounting for actuator gear!)
        for jn, jc in zip(bundle.joint_names, bundle.joint_controls):
            if jc == "pose":
                continue
            aid = act_by_joint.get(jn)
            if aid is None:
                continue
            sq, _ = bundle.joint_layout_q[jn]
            sv, _ = bundle.joint_layout_v[jn]
            va = int(bundle.robot_qvel_indices[sv])
            tau_inv = float(data.qfrc_inverse[va])
            gear = float(model.actuator_gear[aid, 0])
            kp = float(model.actuator_gainprm[aid, 0])
            b0 = float(model.actuator_biasprm[aid, 0])
            b1 = float(model.actuator_biasprm[aid, 1])
            b2 = float(model.actuator_biasprm[aid, 2])
            if abs(kp) > 1e-9 and abs(gear) > 1e-9:
                # tau = gear * (kp * ctrl + b0 + b1 * gear * q + b2 * gear * v) = tau_inv
                u_val = (tau_inv / gear - b0 - b1 * gear * q_mid[sq] - b2 * gear * v_mid[sv]) / kp
            else:
                u_val = q_mid[sq]
            if model.actuator_ctrllimited[aid]:
                lo, hi = float(model.actuator_ctrlrange[aid, 0]), float(model.actuator_ctrlrange[aid, 1])
                u_val = float(np.clip(u_val, lo, hi))
            u_t[sq] = u_val

        # Invert floating-root SE(3) pose servos
        for side in bundle.all_sides:
            hs = bundle.hands[side]
            if hs.arm_control != "pose" or hs.pose_servo_gains is None:
                continue
            jn = hs.arm_joints[0]
            sq, _ = bundle.joint_layout_q[jn]
            sv, _ = bundle.joint_layout_v[jn]
            va = int(bundle.robot_qvel_indices[sv])
            p_mid = q_mid[sq : sq + 3]
            q_ori = np_quat_normalize(q_mid[sq + 3 : sq + 7])
            v_lin = v_mid[sv : sv + 3]
            w_body = v_mid[sv + 3 : sv + 6]

            # In MuJoCo mj_inverse for a free joint, qfrc_inverse[va:va+3] is world force at COM,
            # and qfrc_inverse[va+3:va+6] is body-frame torque about the joint/body COM.
            f_inv_w = data.qfrc_inverse[va : va + 3].copy()
            tau_inv_b = data.qfrc_inverse[va + 3 : va + 6].copy()

            max_f = hs.pose_servo_gains.get("max_force")
            if max_f is not None and max_f > 0.0:
                fn = float(np.linalg.norm(f_inv_w))
                if fn > float(max_f):
                    f_inv_w *= float(max_f) / fn
            max_t = hs.pose_servo_gains.get("max_torque")
            if max_t is not None and max_t > 0.0:
                tn = float(np.linalg.norm(tau_inv_b))
                if tn > float(max_t):
                    tau_inv_b *= float(max_t) / tn

            kp_t = hs.pose_servo_gains["kp_t"]
            kd_t = hs.pose_servo_gains["kd_t"]
            kp_r = hs.pose_servo_gains["kp_r"]
            kd_r = hs.pose_servo_gains["kd_r"]

            p_tgt = p_mid + (f_inv_w + kd_t * v_lin) / max(kp_t, 1e-9)
            rv_tgt = (tau_inv_b + kd_r * w_body) / max(kp_r, 1e-9)
            # Clamp extreme inverse-dynamics spike on rotation
            rv_norm = np.linalg.norm(rv_tgt)
            if rv_norm > 1.5:
                rv_tgt = rv_tgt * (1.5 / rv_norm)
            q_tgt = np_quat_normalize(np_quat_mul(q_ori, np_rotvec_to_quat(rv_tgt)))
            u_t[sq : sq + 3] = p_tgt
            u_t[sq + 3 : sq + 7] = q_tgt

        u_id[t] = u_t
    return u_id
