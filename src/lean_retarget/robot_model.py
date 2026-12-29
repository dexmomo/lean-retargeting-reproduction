"""Batched PyTorch GPU forward kinematics and analytic geometric Jacobians from MJCF.

Supports:
- Floating-wrist free joints (6-DoF tangent space: [dp_world, dtheta_body])
- Hinge / slide joints (1-DoF), including multiple joints per body with exact intermediate frames
- Exact 21-keypoint Sharpa Wave <-> MANO mapping with pad-arc fingertip offsets
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from lean_retarget.math_utils import axis_angle_to_quat, quat_apply, quat_mul, quat_normalize
from lean_retarget.task_io import DEFAULT_ROBOT_TIP_OFFSETS, FINGER_NAMES, TaskBundle

# 21-keypoint Sharpa Wave mapping in MANO native order:
# 0: wrist, 1-3: index, 4-6: middle, 7-9: pinky, 10-12: ring, 13-15: thumb, 16-20: tips (t,i,m,r,p)
SHARPA_KEYPOINT_BODIES = [
    "{side}_hand_C_MC",
    "{side}_index_PP",
    "{side}_index_MP",
    "{side}_index_DP",
    "{side}_middle_PP",
    "{side}_middle_MP",
    "{side}_middle_DP",
    "{side}_pinky_PP",
    "{side}_pinky_MP",
    "{side}_pinky_DP",
    "{side}_ring_PP",
    "{side}_ring_MP",
    "{side}_ring_DP",
    "{side}_thumb_MC",
    "{side}_thumb_PP",
    "{side}_thumb_DP",
    "{side}_thumb_fingertip",
    "{side}_index_fingertip",
    "{side}_middle_fingertip",
    "{side}_ring_fingertip",
    "{side}_pinky_fingertip",
]


@dataclass
class HandKeypointBinding:
    side: str
    body_ids: list[int]  # 21 body ids in model
    local_offsets: torch.Tensor  # (21, 3)
    wrist_body_id: int
    wrist_frame_quat: torch.Tensor  # (4,) wxyz
    last_joint_body_ids: list[int]  # 5 bodies corresponding to DIP/IP (for Eq. 6 tip vectors)


class BatchedRobotKinematics:
    """Fast batched GPU FK + exact tangent-space geometric Jacobians for a MuJoCo robot."""

    def __init__(self, bundle: TaskBundle, device: str | torch.device = "cuda") -> None:
        self.bundle = bundle
        self.model = bundle.model
        self.device = torch.device(device)
        self.dtype = torch.float32

        m = self.model
        self.nbody = int(m.nbody)
        self.n_q = int(bundle.robot_q_dim)
        self.n_v = int(bundle.robot_v_dim)

        self.qpos_to_rq: dict[int, int] = {int(qa): i for i, qa in enumerate(bundle.robot_qpos_indices)}
        self.qvel_to_rv: dict[int, int] = {int(va): i for i, va in enumerate(bundle.robot_qvel_indices)}

        self.parent_id = [int(m.body_parentid[b]) for b in range(self.nbody)]
        self.body_pos = torch.tensor(m.body_pos, dtype=self.dtype, device=self.device)
        self.body_quat = quat_normalize(torch.tensor(m.body_quat, dtype=self.dtype, device=self.device))

        self.body_joints: list[list[tuple[int, int, int, int, torch.Tensor, torch.Tensor, float]]] = [
            [] for _ in range(self.nbody)
        ]
        self.robot_joint_info: list[tuple[int, int, int, int, int]] = []
        for jid in range(m.njnt):
            qa = int(m.jnt_qposadr[jid])
            if qa not in self.qpos_to_rq:
                continue
            bid = int(m.jnt_bodyid[jid])
            jtype = int(m.jnt_type[jid])
            rq_s = self.qpos_to_rq[qa]
            rv_s = self.qvel_to_rv[int(m.jnt_dofadr[jid])]
            jpos = torch.tensor(m.jnt_pos[jid], dtype=self.dtype, device=self.device)
            jaxis = torch.tensor(m.jnt_axis[jid], dtype=self.dtype, device=self.device)
            jaxis = jaxis / jaxis.norm().clamp_min(1e-12)
            jref = float(m.qpos0[qa]) if jtype in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE) else 0.0
            self.body_joints[bid].append((jtype, rq_s, rv_s, qa, jpos, jaxis, jref))
            self.robot_joint_info.append((bid, jtype, rq_s, rv_s, jid))

        needed = set()
        for bid, *_ in self.robot_joint_info:
            needed.add(bid)
        for b in range(self.nbody):
            cur = b
            while cur > 0:
                if cur in needed:
                    needed.add(b)
                    break
                cur = self.parent_id[cur]
        anc = set()
        for b in needed:
            cur = b
            while cur > 0:
                anc.add(cur)
                cur = self.parent_id[cur]
        self.fk_bodies = sorted(anc)
        self.fk_body_set = set(self.fk_bodies)

        self.body_ancestors: list[list[tuple[int, int, int, torch.Tensor, torch.Tensor]]] = [
            [] for _ in range(self.nbody)
        ]
        for b in self.fk_bodies:
            chain = []
            cur = b
            while cur > 0:
                for jtype, rq_s, rv_s, qa, jpos, jaxis, _jref in self.body_joints[cur]:
                    chain.append((cur, jtype, rv_s, jpos, jaxis))
                cur = self.parent_id[cur]
            self.body_ancestors[b] = chain

        self.hand_bindings: dict[str, HandKeypointBinding] = {}
        for side in bundle.active_sides:
            hs = bundle.hands[side]
            wb_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, hs.wrist_body)
            wf = np.asarray(hs.wrist_frame_in_body, dtype=np.float64)
            bids: list[int] = []
            offsets = np.zeros((21, 3), dtype=np.float64)
            kp_patterns = bundle.keypoint_body_patterns or SHARPA_KEYPOINT_BODIES
            tip_offsets = bundle.robot_tip_offsets or DEFAULT_ROBOT_TIP_OFFSETS
            for k, tmpl in enumerate(kp_patterns):
                bname = hs.wrist_body if k == 0 else tmpl.format(side=side)
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
                if bid < 0:
                    raise ValueError(f"Expected robot body {bname!r} not found in MJCF")
                bids.append(int(bid))
            offsets[0] = wf[:3]
            for f_idx, fname in enumerate(FINGER_NAMES):
                _, local_xyz = tip_offsets[fname]
                offsets[16 + f_idx] = local_xyz
            last_ids = [bids[15], bids[3], bids[6], bids[12], bids[9]]
            self.hand_bindings[side] = HandKeypointBinding(
                side=side,
                body_ids=bids,
                local_offsets=torch.tensor(offsets, dtype=self.dtype, device=self.device),
                wrist_body_id=int(wb_id),
                wrist_frame_quat=quat_normalize(torch.tensor(wf[3:7], dtype=self.dtype, device=self.device)),
                last_joint_body_ids=last_ids,
            )

        self.q_lower = torch.full((self.n_v,), -1e6, dtype=self.dtype, device=self.device)
        self.q_upper = torch.full((self.n_v,), 1e6, dtype=self.dtype, device=self.device)
        self.is_free_dof = torch.zeros((self.n_v,), dtype=torch.bool, device=self.device)
        self.is_finger_dof = torch.zeros((self.n_v,), dtype=self.dtype, device=self.device)
        finger_names_all = set()
        for side in bundle.active_sides:
            finger_names_all.update(bundle.hands[side].finger_joints)
        for jn, jc in zip(bundle.joint_names, bundle.joint_controls):
            sv, ev = bundle.joint_layout_v[jn]
            if jc == "pose":
                self.is_free_dof[sv:ev] = True
            else:
                lo, hi = bundle.jnt_range.get(jn, bundle.ctrl_range[jn])
                self.q_lower[sv] = lo
                self.q_upper[sv] = hi
                if jn in finger_names_all:
                    self.is_finger_dof[sv] = 1.0

    def _fk_with_joint_frames(
        self, robot_q: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[tuple[int, int], torch.Tensor], dict[tuple[int, int], torch.Tensor], dict[tuple[int, int], torch.Tensor]]:
        """Batched FK also capturing exact intermediate joint anchors, axes, and free-joint quats."""
        B = robot_q.shape[0]
        pos = torch.zeros((B, self.nbody, 3), dtype=self.dtype, device=self.device)
        quat = torch.zeros((B, self.nbody, 4), dtype=self.dtype, device=self.device)
        quat[..., 0] = 1.0
        j_anchor: dict[tuple[int, int], torch.Tensor] = {}
        j_axis_w: dict[tuple[int, int], torch.Tensor] = {}
        j_free_q: dict[tuple[int, int], torch.Tensor] = {}

        for b in self.fk_bodies:
            p = self.parent_id[b]
            bp = pos[:, p] + quat_apply(quat[:, p], self.body_pos[b].expand(B, -1))
            bq = quat_mul(quat[:, p], self.body_quat[b].expand(B, -1))
            for jtype, rq_s, rv_s, _qa, jpos, jaxis, jref in self.body_joints[b]:
                if jtype == mujoco.mjtJoint.mjJNT_FREE:
                    bp = robot_q[:, rq_s : rq_s + 3]
                    bq = quat_normalize(robot_q[:, rq_s + 3 : rq_s + 7])
                    j_anchor[(b, rv_s)] = bp
                    j_free_q[(b, rv_s)] = bq
                elif jtype == mujoco.mjtJoint.mjJNT_HINGE:
                    ang = robot_q[:, rq_s] - jref
                    anchor_w = bp + quat_apply(bq, jpos.expand(B, -1))
                    axis_w = quat_apply(bq, jaxis.expand(B, -1))
                    j_anchor[(b, rv_s)] = anchor_w
                    j_axis_w[(b, rv_s)] = axis_w
                    dq = axis_angle_to_quat(jaxis.expand(B, -1), ang)
                    bq = quat_normalize(quat_mul(bq, dq))
                    bp = anchor_w - quat_apply(bq, jpos.expand(B, -1))
                elif jtype == mujoco.mjtJoint.mjJNT_SLIDE:
                    axis_w = quat_apply(bq, jaxis.expand(B, -1))
                    j_axis_w[(b, rv_s)] = axis_w
                    disp = (robot_q[:, rq_s] - jref).unsqueeze(-1) * jaxis.expand(B, -1)
                    bp = bp + quat_apply(bq, disp)
            pos[:, b] = bp
            quat[:, b] = bq
        return pos, quat, j_anchor, j_axis_w, j_free_q

    def forward_kinematics(self, robot_q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute world body poses (B, nbody, 3) and (B, nbody, 4) wxyz."""
        single = robot_q.ndim == 1
        if single:
            robot_q = robot_q.unsqueeze(0)
        pos, quat, _, _, _ = self._fk_with_joint_frames(robot_q)
        if single:
            return pos[0], quat[0]
        return pos, quat

    def compute_points_and_jacobians(
        self, robot_q: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Return per active hand:
        - kp_pos: (B, 21, 3) world positions
        - kp_jac: (B, 21, 3, n_v) analytic tangent-space Jacobians (exact for multi-joint bodies!)
        - wrist_quat: (B, 4) wxyz world orientation
        - wrist_rot_jac: (B, 3, n_v) world-frame angular velocity Jacobian
        """
        single = robot_q.ndim == 1
        if single:
            robot_q = robot_q.unsqueeze(0)
        B = robot_q.shape[0]
        pos, quat, j_anchor, j_axis_w, j_free_q = self._fk_with_joint_frames(robot_q)

        kp_pos_out: dict[str, torch.Tensor] = {}
        kp_jac_out: dict[str, torch.Tensor] = {}
        wquat_out: dict[str, torch.Tensor] = {}
        wrot_jac_out: dict[str, torch.Tensor] = {}

        for side, hb in self.hand_bindings.items():
            kp = torch.empty((B, 21, 3), dtype=self.dtype, device=self.device)
            jac = torch.zeros((B, 21, 3, self.n_v), dtype=self.dtype, device=self.device)
            for k in range(21):
                bid = hb.body_ids[k]
                off = hb.local_offsets[k].expand(B, -1)
                pw = pos[:, bid] + quat_apply(quat[:, bid], off)
                kp[:, k] = pw
                for jbid, jtype, rv_s, _jpos, _jaxis in self.body_ancestors[bid]:
                    if jtype == mujoco.mjtJoint.mjJNT_FREE:
                        jac[:, k, 0, rv_s + 0] = 1.0
                        jac[:, k, 1, rv_s + 1] = 1.0
                        jac[:, k, 2, rv_s + 2] = 1.0
                        r = pw - j_anchor[(jbid, rv_s)]
                        qb = j_free_q[(jbid, rv_s)]
                        for c in range(3):
                            e = torch.zeros((B, 3), dtype=self.dtype, device=self.device)
                            e[:, c] = 1.0
                            ax_w = quat_apply(qb, e)
                            jac[:, k, :, rv_s + 3 + c] = torch.cross(ax_w, r, dim=-1)
                    elif jtype == mujoco.mjtJoint.mjJNT_HINGE:
                        ax_w = j_axis_w[(jbid, rv_s)]
                        r = pw - j_anchor[(jbid, rv_s)]
                        jac[:, k, :, rv_s] = torch.cross(ax_w, r, dim=-1)
                    elif jtype == mujoco.mjtJoint.mjJNT_SLIDE:
                        jac[:, k, :, rv_s] = j_axis_w[(jbid, rv_s)]

            wb = hb.wrist_body_id
            wquat = quat_normalize(quat_mul(quat[:, wb], hb.wrist_frame_quat.expand(B, -1)))
            wrj = torch.zeros((B, 3, self.n_v), dtype=self.dtype, device=self.device)
            for jbid, jtype, rv_s, _jpos, _jaxis in self.body_ancestors[wb]:
                if jtype == mujoco.mjtJoint.mjJNT_FREE:
                    qb = j_free_q[(jbid, rv_s)]
                    for c in range(3):
                        e = torch.zeros((B, 3), dtype=self.dtype, device=self.device)
                        e[:, c] = 1.0
                        wrj[:, :, rv_s + 3 + c] = quat_apply(qb, e)
                elif jtype == mujoco.mjtJoint.mjJNT_HINGE:
                    wrj[:, :, rv_s] = j_axis_w[(jbid, rv_s)]

            kp_pos_out[side] = kp[0] if single else kp
            kp_jac_out[side] = jac[0] if single else jac
            wquat_out[side] = wquat[0] if single else wquat
            wrot_jac_out[side] = wrj[0] if single else wrj

        return kp_pos_out, kp_jac_out, wquat_out, wrot_jac_out

    def apply_tangent_step(self, robot_q: torch.Tensor, dq: torch.Tensor) -> torch.Tensor:
        """Apply tangent-space step dq (..., n_v) to robot_q (..., n_q) on SE(3) x R^m."""
        out = robot_q.clone()
        for jn, jc in zip(self.bundle.joint_names, self.bundle.joint_controls):
            sq, eq = self.bundle.joint_layout_q[jn]
            sv, ev = self.bundle.joint_layout_v[jn]
            if jc == "pose":
                out[..., sq : sq + 3] = robot_q[..., sq : sq + 3] + dq[..., sv : sv + 3]
                rv = dq[..., sv + 3 : sv + 6]
                theta = torch.linalg.norm(rv, dim=-1, keepdim=True)
                half = 0.5 * theta
                sinc = torch.where(theta < 1e-6, 0.5 - theta * theta / 48.0, torch.sin(half) / theta.clamp_min(1e-12))
                step_q = torch.cat([torch.cos(half), rv * sinc], dim=-1)
                out[..., sq + 3 : sq + 7] = quat_normalize(quat_mul(robot_q[..., sq + 3 : sq + 7], step_q))
            else:
                lo, hi = self.bundle.jnt_range.get(jn, self.bundle.ctrl_range[jn])
                out[..., sq] = (robot_q[..., sq] + dq[..., sv]).clamp(lo, hi)
        return out

    def tangent_diff(self, q_a: torch.Tensor, q_b: torch.Tensor) -> torch.Tensor:
        """Compute tangent difference (q_a - q_b) in R^n_v (body-frame rotvec for free wrists)."""
        from lean_retarget.math_utils import quat_conj, quat_to_rotvec

        dv = torch.empty((*q_a.shape[:-1], self.n_v), dtype=q_a.dtype, device=q_a.device)
        for jn, jc in zip(self.bundle.joint_names, self.bundle.joint_controls):
            sq, _ = self.bundle.joint_layout_q[jn]
            sv, _ = self.bundle.joint_layout_v[jn]
            if jc == "pose":
                dv[..., sv : sv + 3] = q_a[..., sq : sq + 3] - q_b[..., sq : sq + 3]
                rel = quat_mul(quat_conj(q_b[..., sq + 3 : sq + 7]), q_a[..., sq + 3 : sq + 7])
                dv[..., sv + 3 : sv + 6] = quat_to_rotvec(rel)
            else:
                dv[..., sv] = q_a[..., sq] - q_b[..., sq]
        return dv

    def clamp_limits(self, robot_q: torch.Tensor) -> torch.Tensor:
        out = robot_q.clone()
        for jn, jc in zip(self.bundle.joint_names, self.bundle.joint_controls):
            sq, _ = self.bundle.joint_layout_q[jn]
            if jc == "pose":
                out[..., sq + 3 : sq + 7] = quat_normalize(out[..., sq + 3 : sq + 7])
            else:
                lo, hi = self.bundle.jnt_range.get(jn, self.bundle.ctrl_range[jn])
                out[..., sq] = out[..., sq].clamp(lo, hi)
        return out
