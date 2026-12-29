"""Unified h2r_io task loader for LeanRetarget.

Supports:
- Floating-wrist (`control: pose`) and arm-mounted (`control: position`) robots
- Single-hand (left or right) and bimanual tasks
- Single-object, multi-object, and articulated (hinged) objects
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import h2r_io
import mujoco
import numpy as np
import yaml

from lean_retarget.math_utils import (
    np_ang_vel_body_from_quats,
    np_quat_continuous_sign,
    np_resample_linear,
    np_resample_quat,
)

# Default Sharpa Wave <-> MANO correspondence (from h2r-bench conf/evaluation/hands/sharpa_wave/correspondence.yaml)
DEFAULT_MANO_AXES_IN_WRIST = {
    "right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=np.float64),
    "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float64),
}
DEFAULT_MANO_TIP_VERTS = {
    "thumb": 766,
    "index": 327,
    "middle": 442,
    "ring": 578,
    "pinky": 694,
}
DEFAULT_ROBOT_TIP_OFFSETS = {
    "thumb": ("{side}_thumb_fingertip", np.array([0.001396, 0.0, 0.000319], dtype=np.float64)),
    "index": ("{side}_index_fingertip", np.array([0.003567, 0.0, -0.001245], dtype=np.float64)),
    "middle": ("{side}_middle_fingertip", np.array([0.003567, 0.0, -0.001245], dtype=np.float64)),
    "ring": ("{side}_ring_fingertip", np.array([0.003567, 0.0, -0.001245], dtype=np.float64)),
    "pinky": ("{side}_pinky_fingertip", np.array([0.003567, 0.0, -0.001245], dtype=np.float64)),
}
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")


@dataclass
class HandSpec:
    side: str
    wrist_body: str
    wrist_frame_in_body: np.ndarray  # (7,) xyz + wxyz
    arm_joints: list[str]
    arm_control: str  # "pose" or "position"
    finger_joints: list[str]
    finger_control: str  # "position"
    pose_servo_gains: dict[str, float] | None  # kp_t, kd_t, kp_r, kd_r
    pose_servo_body: str | None
    mano_axes_in_wrist: np.ndarray  # (3, 3)
    # qpos / qvel indices inside full MjModel
    arm_qpos_adr: list[int] = field(default_factory=list)
    arm_qvel_adr: list[int] = field(default_factory=list)
    finger_qpos_adr: list[int] = field(default_factory=list)
    finger_qvel_adr: list[int] = field(default_factory=list)
    finger_act_ids: list[int] = field(default_factory=list)
    arm_act_ids: list[int] = field(default_factory=list)


@dataclass
class ObjectPartSpec:
    name: str
    body_name: str
    body_id: int
    is_scoring: bool
    is_root: bool
    root_name: str
    sample_points_local: np.ndarray  # (K, 3)
    mass: float


@dataclass
class ObjectJointSpec:
    name: str
    mjcf_name: str
    joint_id: int
    qpos_adr: int
    dof_adr: int
    reference_key: str
    lower: float
    upper: float


@dataclass
class TaskBundle:
    task_dir: Path
    task: Any  # h2r_io.Task
    model: mujoco.MjModel
    scene_xml_path: Path
    dataset: str
    profile: str
    duration_s: float
    reference_hz: float
    physics_dt: float
    active_sides: list[str]
    all_sides: list[str]
    hands: dict[str, HandSpec]
    joint_names: list[str]
    joint_controls: list[str]
    joint_layout_q: dict[str, tuple[int, int]]  # name -> (start, end) in robot_q
    joint_layout_v: dict[str, tuple[int, int]]  # name -> (start, end) in robot_v
    robot_q_dim: int
    robot_v_dim: int
    robot_qpos_indices: np.ndarray  # (robot_q_dim,) indices into full MjModel.qpos
    robot_qvel_indices: np.ndarray  # (robot_v_dim,) indices into full MjModel.qvel
    ctrl_range: dict[str, tuple[float, float]]
    ctrl_limited: dict[str, bool]
    # Objects
    part_order: list[str]
    scoring_parts: list[str]
    parts: dict[str, ObjectPartSpec]
    object_roots: list[str]  # root part names in object_binding["roots"] order
    object_root_body_names: list[str]
    object_root_body_ids: list[int]
    object_root_qpos_adr: list[int]
    object_root_qvel_adr: list[int]
    object_groups: dict[str, list[str]]  # root_name -> [part names in this object]
    object_joints: list[ObjectJointSpec]
    table_body_id: int | None
    table_pos_m: np.ndarray | None
    # Reference arrays at native reference_hz
    ref_time_s: np.ndarray  # (T_ref,)
    ref_part_pos: np.ndarray  # (T_ref, P, 3)
    ref_part_quat: np.ndarray  # (T_ref, P, 4)
    ref_obj_joints: np.ndarray  # (T_ref, J_obj)
    ref_mano_joints: dict[str, np.ndarray]  # side -> (T_ref, 21, 3)
    ref_mano_tips: dict[str, np.ndarray]  # side -> (T_ref, 5, 3) pad-arc fingertips
    ref_mano_wrist_quat: dict[str, np.ndarray]  # side -> (T_ref, 4)
    ref_mano_verts: dict[str, np.ndarray]  # side -> (T_ref, 778, 3)
    ref_mano_faces: dict[str, np.ndarray]  # side -> (F, 3)
    # Inactive hand parking target (world pose / joint angles)
    parked_robot_q: np.ndarray  # (robot_q_dim,) full default parked state
    # Surface points cache for evaluation / reward
    eval_surface_points: dict[str, np.ndarray]  # part_name -> (128, 3)
    # Physical MJCF joint limits (separate from actuator ctrl_range)
    jnt_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    hand_name: str = "sharpa_wave"
    robot_tip_offsets: dict[str, tuple[str, np.ndarray]] = field(default_factory=lambda: dict(DEFAULT_ROBOT_TIP_OFFSETS))
    keypoint_body_patterns: list[str] = field(default_factory=list)
    finger_body_patterns: dict[str, list[str]] = field(default_factory=dict)

    def resample_reference(self, hz: float) -> dict[str, Any]:
        """Linearly/SLERP resample the demonstration to a uniform grid at `hz`."""
        dt = 1.0 / float(hz)
        n_frames = int(np.floor(self.duration_s * hz + 1e-9)) + 1
        dst_times = np.arange(n_frames, dtype=np.float64) * dt
        dst_times = np.minimum(dst_times, self.ref_time_s[-1])

        P = len(self.part_order)
        part_pos = np_resample_linear(self.ref_part_pos, self.ref_time_s, dst_times)
        part_quat = np.empty((n_frames, P, 4), dtype=np.float64)
        for p in range(P):
            part_quat[:, p] = np_resample_quat(self.ref_part_quat[:, p], self.ref_time_s, dst_times)

        if self.ref_obj_joints.shape[1] > 0:
            obj_j = np_resample_linear(self.ref_obj_joints, self.ref_time_s, dst_times)
        else:
            obj_j = np.zeros((n_frames, 0), dtype=np.float64)

        mano_joints = {}
        mano_tips = {}
        mano_wrist_quat = {}
        mano_verts = {}
        for side in self.active_sides:
            mano_joints[side] = np_resample_linear(self.ref_mano_joints[side], self.ref_time_s, dst_times)
            mano_tips[side] = np_resample_linear(self.ref_mano_tips[side], self.ref_time_s, dst_times)
            mano_wrist_quat[side] = np_resample_quat(
                self.ref_mano_wrist_quat[side], self.ref_time_s, dst_times
            )
            if side in self.ref_mano_verts:
                mano_verts[side] = np_resample_linear(self.ref_mano_verts[side], self.ref_time_s, dst_times)

        # Build object part linear/angular velocities
        part_lin_vel = np.zeros_like(part_pos)
        part_ang_vel = np.zeros_like(part_pos)
        if n_frames > 1:
            dp = np.diff(part_pos, axis=0) / dt
            part_lin_vel[0] = dp[0]
            part_lin_vel[-1] = dp[-1]
            if n_frames > 2:
                part_lin_vel[1:-1] = 0.5 * (dp[:-1] + dp[1:])
            for p in range(P):
                part_ang_vel[:, p] = np_ang_vel_body_from_quats(part_quat[:, p], dt)

        # Build full object MjModel qpos frames for collision checking
        n_obj_q = self.model.nq
        obj_qpos_template = self.model.qpos0.copy()
        obj_qpos_seq = np.repeat(obj_qpos_template[None, :], n_frames, axis=0)
        for r_idx, root_name in enumerate(self.object_roots):
            adr = self.object_root_qpos_adr[r_idx]
            p_idx = self.part_order.index(root_name)
            obj_qpos_seq[:, adr : adr + 3] = part_pos[:, p_idx]
            obj_qpos_seq[:, adr + 3 : adr + 7] = part_quat[:, p_idx]
        for j_idx, oj in enumerate(self.object_joints):
            obj_qpos_seq[:, oj.qpos_adr] = obj_j[:, j_idx]

        return {
            "time_s": dst_times,
            "dt": dt,
            "hz": float(hz),
            "part_pos": part_pos,
            "part_quat": part_quat,
            "part_lin_vel": part_lin_vel,
            "part_ang_vel": part_ang_vel,
            "obj_joints": obj_j,
            "mano_joints": mano_joints,
            "mano_tips": mano_tips,
            "mano_wrist_quat": mano_wrist_quat,
            "mano_verts": mano_verts,
            "obj_qpos_seq": obj_qpos_seq,
        }

    def robot_q_dict_from_array(self, robot_q: np.ndarray) -> dict[str, Any]:
        """Convert flat robot_q array to h2r-evaluation-v2 joint_targets dict."""
        out: dict[str, Any] = {}
        for name, control in zip(self.joint_names, self.joint_controls):
            s, e = self.joint_layout_q[name]
            if control == "pose":
                out[name] = [float(x) for x in robot_q[s:e]]
            else:
                out[name] = float(robot_q[s])
        return out

    def robot_q_array_from_dict(self, targets: dict[str, Any]) -> np.ndarray:
        q = np.zeros(self.robot_q_dim, dtype=np.float64)
        for name, control in zip(self.joint_names, self.joint_controls):
            s, e = self.joint_layout_q[name]
            if control == "pose":
                q[s:e] = np.asarray(targets[name], dtype=np.float64)
            else:
                q[s] = float(targets[name])
        return q


def _load_hand_yaml(filename: str, bench_root: Path | None = None, hand_name: str = "sharpa_wave") -> dict[str, Any] | None:
    names = [hand_name] if hand_name != "sharpa_wave" else ["sharpa_wave"]
    candidates = []
    for hname in names:
        if bench_root is not None:
            candidates.append(bench_root / f"conf/evaluation/hands/{hname}/{filename}")
        candidates.append(
            Path(os.environ.get("H2R_BENCH_ROOT", "./h2r-bench")) / "conf" / "evaluation" / "hands" / hname / filename
        )
    for p in candidates:
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                return yaml.safe_load(f)
    return None


def _load_correspondence_yaml(bench_root: Path | None = None, hand_name: str = "sharpa_wave") -> dict[str, Any] | None:
    return _load_hand_yaml("correspondence.yaml", bench_root=bench_root, hand_name=hand_name)


def _load_keypoints_yaml(bench_root: Path | None = None, hand_name: str = "sharpa_wave") -> dict[str, Any] | None:
    return _load_hand_yaml("keypoints.yaml", bench_root=bench_root, hand_name=hand_name)


def _load_fingers_yaml(bench_root: Path | None = None, hand_name: str = "sharpa_wave") -> dict[str, Any] | None:
    return _load_hand_yaml("fingers.yaml", bench_root=bench_root, hand_name=hand_name)


def _sample_body_surface_points(
    model: mujoco.MjModel, body_id: int, num_points: int = 128, seed: int = 0
) -> np.ndarray:
    """Deterministic fallback surface-point sampling on a body's collision/visual meshes."""
    rng = np.random.default_rng(seed)
    pts_list = []
    for gid in range(model.ngeom):
        if model.geom_bodyid[gid] != body_id:
            continue
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[gid]
            vadr = model.mesh_vertadr[mid]
            vnum = model.mesh_vertnum[mid]
            verts = model.mesh_vert[vadr : vadr + vnum].astype(np.float64)
            if model.geom_pos[gid].any() or not np.allclose(model.geom_quat[gid], [1, 0, 0, 0]):
                mat = np.zeros(9)
                mujoco.mju_quat2Mat(mat, model.geom_quat[gid])
                verts = verts @ mat.reshape(3, 3).T + model.geom_pos[gid]
            pts_list.append(verts)
    if pts_list:
        all_pts = np.concatenate(pts_list, axis=0)
        if len(all_pts) >= num_points:
            idx = rng.choice(len(all_pts), size=num_points, replace=False)
            return all_pts[idx]
        idx = rng.choice(len(all_pts), size=num_points, replace=True)
        return all_pts[idx]
    return np.zeros((num_points, 3), dtype=np.float64)


def load_task_bundle(task_dir: str | Path, bench_root: str | Path | None = None) -> TaskBundle:
    task_path = Path(task_dir).resolve()
    task = h2r_io.load_task(task_path)
    demo = task.demo
    robot = task.robot
    semantics = robot.semantics

    scene_xml_path = task_path / "scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene_xml_path))

    # Correspondence, keypoint, and finger region configs (per hand model)
    hand_name = str(semantics.get("hand", "sharpa_wave"))
    b_root = Path(bench_root) if bench_root else None
    corr = _load_correspondence_yaml(b_root, hand_name=hand_name)
    kp_cfg = _load_keypoints_yaml(b_root, hand_name=hand_name)
    fg_cfg = _load_fingers_yaml(b_root, hand_name=hand_name)
    mano_axes_map = dict(DEFAULT_MANO_AXES_IN_WRIST)
    mano_tip_verts = dict(DEFAULT_MANO_TIP_VERTS)
    robot_tip_offsets: dict[str, tuple[str, np.ndarray]] = dict(DEFAULT_ROBOT_TIP_OFFSETS)
    if corr is not None:
        for s in ("left", "right"):
            if s in corr.get("wrist", {}).get("mano_axes_in_wrist_frame", {}):
                mano_axes_map[s] = np.asarray(
                    corr["wrist"]["mano_axes_in_wrist_frame"][s], dtype=np.float64
                )
        mano_tip_verts.update(corr.get("fingertips", {}).get("mano_vertices", {}))
        robot_tips_raw = corr.get("fingertips", {}).get("robot", {})
        if robot_tips_raw:
            robot_tip_offsets = {
                fn: (str(robot_tips_raw[fn]["body"]), np.asarray(robot_tips_raw[fn]["xyz"], dtype=np.float64))
                for fn in FINGER_NAMES
            }
    elif hand_name != "sharpa_wave":
        raise FileNotFoundError(f"Missing correspondence.yaml for hand {hand_name!r}")

    keypoint_body_patterns: list[str] = []
    if kp_cfg is not None and "keypoints" in kp_cfg:
        kp = kp_cfg["keypoints"]
        # MANO native 21-keypoint order:
        # 0: wrist, 1-3: index, 4-6: middle, 7-9: pinky, 10-12: ring, 13-15: thumb, 16-20: tips (t,i,m,r,p)
        keypoint_body_patterns = [
            "{wrist_body}",
            *kp["index"][:3],
            *kp["middle"][:3],
            *kp["pinky"][:3],
            *kp["ring"][:3],
            *kp["thumb"][:3],
            *(robot_tip_offsets[fn][0] for fn in FINGER_NAMES),
        ]
    elif hand_name != "sharpa_wave":
        raise FileNotFoundError(f"Missing keypoints.yaml for hand {hand_name!r}")

    finger_body_patterns: dict[str, list[str]] = {}
    if fg_cfg is not None and "fingers" in fg_cfg:
        finger_body_patterns = {str(k): [str(x) for x in v] for k, v in fg_cfg["fingers"].items()}

    # Joint layout from h2r_io
    roles = h2r_io.joint_roles(semantics)

    # Extract ordered joint lists from semantics
    joint_names: list[str] = []
    joint_controls: list[str] = []
    if "joint_names" in semantics:
        joint_names = list(semantics["joint_names"])
        joint_controls = [roles[n]["control"] for n in joint_names]
    else:
        for n, r in roles.items():
            joint_names.append(n)
            joint_controls.append(r["control"])

    q_idx_list: list[int] = []
    v_idx_list: list[int] = []
    joint_layout_q: dict[str, tuple[int, int]] = {}
    joint_layout_v: dict[str, tuple[int, int]] = {}
    qc = 0
    vc = 0
    act_by_joint: dict[int, int] = {}
    for aid in range(model.nu):
        if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            continue
        jid = int(model.actuator_trnid[aid, 0])
        act_by_joint[jid] = aid

    ctrl_range: dict[str, tuple[float, float]] = {}
    ctrl_limited: dict[str, bool] = {}
    jnt_range: dict[str, tuple[float, float]] = {}

    for n, c in zip(joint_names, joint_controls):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        if jid < 0:
            raise ValueError(f"Joint {n!r} not found in {scene_xml_path}")
        qa = int(model.jnt_qposadr[jid])
        va = int(model.jnt_dofadr[jid])
        if c == "pose":
            joint_layout_q[n] = (qc, qc + 7)
            joint_layout_v[n] = (vc, vc + 6)
            q_idx_list.extend(range(qa, qa + 7))
            v_idx_list.extend(range(va, va + 6))
            qc += 7
            vc += 6
            ctrl_range[n] = (-1e6, 1e6)
            ctrl_limited[n] = False
            jnt_range[n] = (-1e6, 1e6)
        else:
            joint_layout_q[n] = (qc, qc + 1)
            joint_layout_v[n] = (vc, vc + 1)
            q_idx_list.append(qa)
            v_idx_list.append(va)
            qc += 1
            vc += 1
            aid = act_by_joint.get(jid)
            if aid is not None and bool(model.actuator_ctrllimited[aid]):
                lo_c, hi_c = float(model.actuator_ctrlrange[aid, 0]), float(model.actuator_ctrlrange[aid, 1])
                ctrl_range[n] = (lo_c, hi_c)
                ctrl_limited[n] = True
            elif bool(model.jnt_limited[jid]):
                lo_c, hi_c = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
                ctrl_range[n] = (lo_c, hi_c)
                ctrl_limited[n] = False
            else:
                ctrl_range[n] = (-np.pi, np.pi)
                ctrl_limited[n] = False
            if bool(model.jnt_limited[jid]):
                jnt_range[n] = (float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1]))
            else:
                jnt_range[n] = ctrl_range[n]

    robot_qpos_indices = np.asarray(q_idx_list, dtype=np.int64)
    robot_qvel_indices = np.asarray(v_idx_list, dtype=np.int64)

    # Hands
    pose_servos = semantics.get("pose_servos", {})
    all_sides = sorted(semantics.get("hands", {}).keys())
    active_sides = list(task.hand_sides)
    hands: dict[str, HandSpec] = {}
    for side in all_sides:
        hsem = semantics["hands"][side]
        arm_joints = list(hsem["arm"]["joints"])
        arm_ctrl = str(hsem["arm"]["control"])
        finger_joints = list(hsem["fingers"]["joints"])
        finger_ctrl = str(hsem["fingers"]["control"])

        servo_gains = None
        servo_body = None
        if arm_ctrl == "pose" and arm_joints:
            pj = arm_joints[0]
            ps = pose_servos.get(pj, {})
            if ps:
                servo_body = str(ps["body"])
                if "kp_translation" in ps:
                    servo_gains = {
                        "kp_t": float(ps["kp_translation"]),
                        "kd_t": float(ps["kd_translation"]),
                        "kp_r": float(ps["kp_rotation"]),
                        "kd_r": float(ps["kd_rotation"]),
                    }
                else:
                    t_g = ps.get("translation", {})
                    r_g = ps.get("rotation", {})
                    servo_gains = {
                        "kp_t": float(t_g.get("kp", 300.0)),
                        "kd_t": float(t_g.get("kd", 2.0 * np.sqrt(300.0 * 2.0))),
                        "kp_r": float(r_g.get("kp", 20.0)),
                        "kd_r": float(r_g.get("kd", 2.0 * np.sqrt(20.0 * 0.2))),
                    }
                if ps.get("max_force") is not None:
                    servo_gains["max_force"] = float(ps["max_force"])
                if ps.get("max_torque") is not None:
                    servo_gains["max_torque"] = float(ps["max_torque"])
                limits = ps.get("limits") or {}
                if isinstance(limits, dict):
                    if limits.get("max_force") is not None:
                        servo_gains["max_force"] = float(limits["max_force"])
                    if limits.get("max_torque") is not None:
                        servo_gains["max_torque"] = float(limits["max_torque"])
        hs = HandSpec(
            side=side,
            wrist_body=str(hsem["wrist_body"]),
            wrist_frame_in_body=np.asarray(hsem.get("wrist_frame_in_body", [0, 0, 0, 1, 0, 0, 0]), dtype=np.float64),
            arm_joints=arm_joints,
            arm_control=arm_ctrl,
            finger_joints=finger_joints,
            finger_control=finger_ctrl,
            pose_servo_gains=servo_gains,
            pose_servo_body=servo_body,
            mano_axes_in_wrist=mano_axes_map.get(side, np.eye(3, dtype=np.float64)),
        )
        for jn in arm_joints:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            qa, va = int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])
            if arm_ctrl == "pose":
                hs.arm_qpos_adr.extend(range(qa, qa + 7))
                hs.arm_qvel_adr.extend(range(va, va + 6))
            else:
                hs.arm_qpos_adr.append(qa)
                hs.arm_qvel_adr.append(va)
                if jid in act_by_joint:
                    hs.arm_act_ids.append(act_by_joint[jid])
        for jn in finger_joints:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            hs.finger_qpos_adr.append(int(model.jnt_qposadr[jid]))
            hs.finger_qvel_adr.append(int(model.jnt_dofadr[jid]))
            if jid in act_by_joint:
                hs.finger_act_ids.append(act_by_joint[jid])
        hands[side] = hs

    # Objects & surface points
    part_order = list(demo.part_order)
    scene_json = demo.scene
    scoring_parts = list(scene_json.get("scoring_parts", part_order))

    obj_binding = task.object_binding
    root_names = list(obj_binding.get("roots", []))
    part_binding_map = obj_binding.get("parts", {})
    # Map interaction objects
    object_groups: dict[str, list[str]] = {}
    part_to_root: dict[str, str] = {}
    io_raw = scene_json.get("interaction_objects", {})
    io_entries = list(io_raw.values()) if isinstance(io_raw, dict) else list(io_raw)
    for io_entry in io_entries:
        r_info = io_entry["root"]
        r_part = r_info["part"]
        p_names = list(io_entry.get("parts", {}).keys())
        object_groups[r_part] = p_names
        for pn in p_names:
            part_to_root[pn] = r_part

    parts: dict[str, ObjectPartSpec] = {}
    eval_surface_points: dict[str, np.ndarray] = {}
    for p in part_order:
        bname = str(part_binding_map.get(p, f"object_{p}"))
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid < 0 and bname != f"object_{p}":
            bname = f"object_{p}"
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid < 0:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, p)
            if bid >= 0:
                bname = p
        spts = None
        surface_geoms_map = obj_binding.get("surface_geoms", {})
        if bid >= 0 and p in surface_geoms_map:
            try:
                from h2r_bench.evaluation.specification import body_surface, content_hash, sample_surface
                verts, faces, _ = body_surface(model, bname, surface_geoms_map[p])
                ident = content_hash({"body": bname, "vertices": verts.tolist(), "faces": faces.tolist()})
                spts, _ = sample_surface(
                    verts, faces, {"num_points_per_body": 128, "candidate_count": 16384, "seed": 0}, ident
                )
                spts = np.asarray(spts, dtype=np.float64)
            except Exception:
                spts = None
        if spts is None:
            spts = _sample_body_surface_points(model, bid, num_points=128, seed=0) if bid >= 0 else np.zeros((128, 3))
        if len(spts) > 128:
            idx = np.linspace(0, len(spts) - 1, 128, dtype=int)
            spts = spts[idx]
        eval_surface_points[p] = spts
        mass = float(model.body_mass[bid]) if bid >= 0 else 0.3
        parts[p] = ObjectPartSpec(
            name=p,
            body_name=bname,
            body_id=bid,
            is_scoring=p in scoring_parts,
            is_root=p in part_to_root and part_to_root[p] == p,
            root_name=part_to_root.get(p, p),
            sample_points_local=spts,
            mass=mass,
        )

    object_roots: list[str] = []
    object_root_body_names: list[str] = []
    object_root_body_ids: list[int] = []
    object_root_qpos_adr: list[int] = []
    object_root_qvel_adr: list[int] = []
    io_raw = scene_json.get("interaction_objects", {})
    io_entries = list(io_raw.values()) if isinstance(io_raw, dict) else list(io_raw)
    for io_entry in io_entries:
        r_info = io_entry["root"]
        r_part = r_info["part"]
        r_body = r_info.get("body", f"object_{r_part}")
        r_jnt = r_info.get("joint")
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, r_body)
        if r_jnt is not None:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, r_jnt)
            if jid >= 0:
                object_roots.append(r_part)
                object_root_body_names.append(r_body)
                object_root_body_ids.append(bid)
                object_root_qpos_adr.append(int(model.jnt_qposadr[jid]))
                object_root_qvel_adr.append(int(model.jnt_dofadr[jid]))

    # Articulated joints
    object_joints: list[ObjectJointSpec] = []
    ref_arrays = demo.arrays
    j_cols = []
    io_raw = scene_json.get("interaction_objects", {})
    io_entries = list(io_raw.values()) if isinstance(io_raw, dict) else list(io_raw)
    for io_entry in io_entries:
        j_raw = io_entry.get("joints", {})
        j_entries = list(j_raw.values()) if isinstance(j_raw, dict) else list(j_raw)
        for jinfo in j_entries:
            mjcf_name = jinfo["mjcf_name"]
            ref_key = jinfo["reference_key"]
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, mjcf_name)
            if jid >= 0 and ref_key in ref_arrays:
                lo = float(model.jnt_range[jid, 0]) if model.jnt_limited[jid] else -np.pi
                hi = float(model.jnt_range[jid, 1]) if model.jnt_limited[jid] else np.pi
                object_joints.append(
                    ObjectJointSpec(
                        name=jinfo.get("name", mjcf_name),
                        mjcf_name=mjcf_name,
                        joint_id=jid,
                        qpos_adr=int(model.jnt_qposadr[jid]),
                        dof_adr=int(model.jnt_dofadr[jid]),
                        reference_key=ref_key,
                        lower=lo,
                        upper=hi,
                    )
                )
                j_cols.append(np.asarray(ref_arrays[ref_key], dtype=np.float64))

    ref_time_s = np.asarray(demo.time_s, dtype=np.float64)
    T_ref = len(ref_time_s)
    P = len(part_order)
    ref_part_pos = np.empty((T_ref, P, 3), dtype=np.float64)
    ref_part_quat = np.empty((T_ref, P, 4), dtype=np.float64)
    for pi, pn in enumerate(part_order):
        pos, quat = demo.part_pose(pn)
        ref_part_pos[:, pi] = np.asarray(pos, dtype=np.float64)
        ref_part_quat[:, pi] = np_quat_continuous_sign(np.asarray(quat, dtype=np.float64))

    ref_obj_joints = np.stack(j_cols, axis=1) if j_cols else np.zeros((T_ref, 0), dtype=np.float64)

    # Human hand references
    ref_mano_joints: dict[str, np.ndarray] = {}
    ref_mano_tips: dict[str, np.ndarray] = {}
    ref_mano_wrist_quat: dict[str, np.ndarray] = {}
    ref_mano_verts: dict[str, np.ndarray] = {}
    ref_mano_faces: dict[str, np.ndarray] = {}
    for side in active_sides:
        h_demo = demo.hands[side]
        jm = np.asarray(h_demo.joints_m, dtype=np.float64)
        ref_mano_joints[side] = jm
        mwq = np.asarray(ref_arrays[f"{side}_mano_quat"][:, 0], dtype=np.float64)
        ref_mano_wrist_quat[side] = np_quat_continuous_sign(mwq)
        if f"{side}_vertices_m" in ref_arrays:
            verts = np.asarray(ref_arrays[f"{side}_vertices_m"], dtype=np.float64)
            ref_mano_verts[side] = verts
            tips = np.stack(
                [verts[:, int(mano_tip_verts[fn])] for fn in FINGER_NAMES],
                axis=1,
            )
            ref_mano_tips[side] = tips
        else:
            ref_mano_tips[side] = jm[:, 16:21].copy()
        if f"{side}_faces" in ref_arrays:
            ref_mano_faces[side] = np.asarray(ref_arrays[f"{side}_faces"], dtype=np.int32)

    # Table metadata
    env_info = scene_json.get("environment", {})
    table_info = env_info.get("table", {})
    table_pos_m = np.asarray(table_info["pos_m"], dtype=np.float64) if "pos_m" in table_info else None
    table_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table")
    if table_body_id < 0:
        table_body_id = None

    # Default parked state (safe open hand away from workspace for inactive hands)
    parked_robot_q = np.zeros(qc, dtype=np.float64)
    center = table_pos_m if table_pos_m is not None else np.array([0.0, 0.0, 0.0])
    for side in all_sides:
        hs = hands[side]
        y_off = -0.65 if side == "left" else 0.65
        if hs.arm_control == "pose":
            jn = hs.arm_joints[0]
            s, e = joint_layout_q[jn]
            parked_robot_q[s:e] = [center[0] - 0.35, center[1] + y_off, center[2] + 0.45, 1.0, 0.0, 0.0, 0.0]
        else:
            for jn in hs.arm_joints:
                s, _ = joint_layout_q[jn]
                lo, hi = jnt_range[jn]
                parked_robot_q[s] = min(max(0.0, lo), hi)
        for jn in hs.finger_joints:
            s, _ = joint_layout_q[jn]
            lo, hi = jnt_range[jn]
            parked_robot_q[s] = min(max(0.0, lo), hi)

    return TaskBundle(
        task_dir=task_path,
        task=task,
        model=model,
        scene_xml_path=scene_xml_path,
        dataset=str(task.dataset),
        profile=str(task.profile),
        duration_s=float(task.duration_s),
        reference_hz=float(demo.reference["reference_hz"]),
        physics_dt=float(task.timestep_s),
        active_sides=active_sides,
        all_sides=all_sides,
        hands=hands,
        joint_names=joint_names,
        joint_controls=joint_controls,
        joint_layout_q=joint_layout_q,
        joint_layout_v=joint_layout_v,
        robot_q_dim=qc,
        robot_v_dim=vc,
        robot_qpos_indices=robot_qpos_indices,
        robot_qvel_indices=robot_qvel_indices,
        ctrl_range=ctrl_range,
        ctrl_limited=ctrl_limited,
        part_order=part_order,
        scoring_parts=scoring_parts,
        parts=parts,
        object_roots=object_roots,
        object_root_body_names=object_root_body_names,
        object_root_body_ids=object_root_body_ids,
        object_root_qpos_adr=object_root_qpos_adr,
        object_root_qvel_adr=object_root_qvel_adr,
        object_groups=object_groups,
        object_joints=object_joints,
        table_body_id=table_body_id,
        table_pos_m=table_pos_m,
        ref_time_s=ref_time_s,
        ref_part_pos=ref_part_pos,
        ref_part_quat=ref_part_quat,
        ref_obj_joints=ref_obj_joints,
        ref_mano_joints=ref_mano_joints,
        ref_mano_tips=ref_mano_tips,
        ref_mano_wrist_quat=ref_mano_wrist_quat,
        ref_mano_verts=ref_mano_verts,
        ref_mano_faces=ref_mano_faces,
        parked_robot_q=parked_robot_q,
        eval_surface_points=eval_surface_points,
        jnt_range=jnt_range,
        hand_name=hand_name,
        robot_tip_offsets=robot_tip_offsets,
        keypoint_body_patterns=keypoint_body_patterns,
        finger_body_patterns=finger_body_patterns,
    )
