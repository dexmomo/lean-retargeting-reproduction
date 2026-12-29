"""Collision-disabled robot-only simulation with exact UniSim FloatingRootServo law.

Matches `unisim/backend/floating_root_servo.py` bit-for-bit:
  force_world = kp_t * (p_tgt - p) - kd_t * v_world
  q_rel = canonicalize(q^-1 * q_tgt)
  torque_body = kp_r * rotvec(q_rel) - kd_r * omega_body
  torque_world = R(q) * torque_body + (-com_offset_world) x force_world
"""

from __future__ import annotations

import mujoco
import numpy as np

from lean_retarget.math_utils import (
    np_quat_apply,
    np_quat_conj,
    np_quat_mul,
    np_quat_normalize,
    np_quat_to_rotvec,
)
from lean_retarget.task_io import TaskBundle


def make_collision_disabled_model(bundle: TaskBundle) -> mujoco.MjModel:
    """Clone the task MjModel with all collisions disabled (Appendix B)."""
    m = mujoco.MjModel.from_xml_path(str(bundle.scene_xml_path))
    m.geom_contype[:] = 0
    m.geom_conaffinity[:] = 0
    return m


def apply_floating_root_servo_xfrc(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    bundle: TaskBundle,
    robot_u: np.ndarray,
    active_sides: list[str] | None = None,
) -> None:
    """Apply exact UniSim FloatingRootServo wrench to each pose-controlled wrist carriage."""
    sides = active_sides if active_sides is not None else bundle.all_sides
    for side in sides:
        hs = bundle.hands[side]
        if hs.arm_control != "pose" or hs.pose_servo_gains is None:
            continue
        jn = hs.arm_joints[0]
        sq, _ = bundle.joint_layout_q[jn]
        p_tgt = robot_u[sq : sq + 3]
        q_tgt = np_quat_normalize(robot_u[sq + 3 : sq + 7])

        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, hs.pose_servo_body)
        qa = hs.arm_qpos_adr[0]
        va = hs.arm_qvel_adr[0]
        p = data.qpos[qa : qa + 3]
        q = np_quat_normalize(data.qpos[qa + 3 : qa + 7])
        v = data.qvel[va : va + 3]
        w = data.qvel[va + 3 : va + 6]

        kp_t = hs.pose_servo_gains["kp_t"]
        kd_t = hs.pose_servo_gains["kd_t"]
        kp_r = hs.pose_servo_gains["kp_r"]
        kd_r = hs.pose_servo_gains["kd_r"]

        force = kp_t * (p_tgt - p) - kd_t * v
        max_f = hs.pose_servo_gains.get("max_force")
        if max_f is not None and max_f > 0.0:
            fn = float(np.linalg.norm(force))
            if fn > float(max_f):
                force = force * (float(max_f) / fn)
        rel = np_quat_mul(np_quat_conj(q), q_tgt)
        rv = np_quat_to_rotvec(rel)
        torque_body = kp_r * rv - kd_r * w
        max_t = hs.pose_servo_gains.get("max_torque")
        if max_t is not None and max_t > 0.0:
            tn = float(np.linalg.norm(torque_body))
            if tn > float(max_t):
                torque_body = torque_body * (float(max_t) / tn)

        torque_world = np_quat_apply(q, torque_body)
        com_offset = np_quat_apply(q, model.body_ipos[bid])
        torque_world = torque_world + np.cross(-com_offset, force)
        data.xfrc_applied[bid, :3] = force
        data.xfrc_applied[bid, 3:] = torque_world


def apply_position_actuators(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    bundle: TaskBundle,
    robot_u: np.ndarray,
) -> None:
    """Write scalar joint position actuator targets to data.ctrl (clipped if model limits)."""
    for aid in range(model.nu):
        if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            continue
        jid = int(model.actuator_trnid[aid, 0])
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if jn in bundle.joint_layout_q:
            sq, _ = bundle.joint_layout_q[jn]
            val = float(robot_u[sq])
            if model.actuator_ctrllimited[aid]:
                val = float(np.clip(val, model.actuator_ctrlrange[aid, 0], model.actuator_ctrlrange[aid, 1]))
            data.ctrl[aid] = val


def step_control_interval(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    bundle: TaskBundle,
    robot_u: np.ndarray,
    n_substeps: int,
) -> None:
    """Advance simulation by one control interval holding `robot_u` constant."""
    apply_position_actuators(model, data, bundle, robot_u)
    for _ in range(n_substeps):
        data.xfrc_applied[:] = 0.0
        apply_floating_root_servo_xfrc(model, data, bundle, robot_u)
        mujoco.mj_step(model, data)


def rollout_command_sequence(
    model: mujoco.MjModel,
    bundle: TaskBundle,
    q0: np.ndarray,
    v0: np.ndarray,
    u_seq: np.ndarray,
    control_dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Roll out robot under command sequence u_seq (T-1, n_q) with collisions disabled.

    Returns:
        q_out: (T, n_q)
        v_out: (T, n_v)
    """
    n_substeps = max(1, int(round(control_dt / model.opt.timestep)))
    T = u_seq.shape[0] + 1
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    data.qvel[:] = 0.0
    data.qpos[bundle.robot_qpos_indices] = q0
    data.qvel[bundle.robot_qvel_indices] = v0
    mujoco.mj_forward(model, data)

    q_out = np.empty((T, bundle.robot_q_dim), dtype=np.float64)
    v_out = np.empty((T, bundle.robot_v_dim), dtype=np.float64)
    q_out[0] = q0
    v_out[0] = v0

    for t in range(T - 1):
        step_control_interval(model, data, bundle, u_seq[t], n_substeps)
        q_out[t + 1] = data.qpos[bundle.robot_qpos_indices]
        v_out[t + 1] = data.qvel[bundle.robot_qvel_indices]
    return q_out, v_out
