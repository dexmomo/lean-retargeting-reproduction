"""Shared minimal observation & residual action encoding (Appendix C-A & C-B).

Used IDENTICALLY by both the GPU training environment (`env.py`) and the CPU
DexRetargetBench evaluation client (`eval/client.py`) to guarantee zero train/eval drift.

Vectorized across all scalar joints (eliminates 26-52 per-joint Python kernel launches!).
"""

from __future__ import annotations

import torch

from lean_retarget.math_utils import (
    quat_conj,
    quat_mul,
    quat_normalize,
    quat_to_rot6d,
    quat_to_rotvec,
    rotvec_to_quat,
)
from lean_retarget.task_io import TaskBundle


class RobotEncoding:
    """Compact pose encoding (pos+rot6d for pose joints, scalar for others) & residual mapping."""

    def __init__(self, bundle: TaskBundle, cfg_p3: dict, device: str | torch.device = "cuda") -> None:
        self.bundle = bundle
        self.device = torch.device(device)

        # Active joints (policy controls active hands; inactive hands stay parked)
        active_set = set()
        active_fingers = set()
        for side in bundle.active_sides:
            hs = bundle.hands[side]
            active_set.update(hs.arm_joints)
            active_set.update(hs.finger_joints)
            active_fingers.update(hs.finger_joints)

        self.joint_entries: list[dict] = []
        enc_dim = 0
        act_dim = 0
        res_scales: list[float] = []
        smooth_scales: list[float] = []
        noise_scales_q: list[float] = []

        rf = float(cfg_p3.get("residual_finger_rad", 0.35))
        ra = float(cfg_p3.get("residual_arm_rad", 0.15))
        rwp = float(cfg_p3.get("residual_wrist_pos_m", 0.08))
        rwr = float(cfg_p3.get("residual_wrist_rot_rad", 0.40))

        rew_cfg = cfg_p3.get("reward", {})
        sm_f = float(rew_cfg.get("smoothness_finger_scale", 15.0))
        sm_wp = float(rew_cfg.get("smoothness_wrist_pos_scale", 6.0))
        sm_wr = float(rew_cfg.get("smoothness_wrist_rot_scale", 30.0))

        nf = float(cfg_p3.get("obs_noise_finger_rad", 0.005))
        nwp = float(cfg_p3.get("obs_noise_wrist_pos_m", 0.002))
        nwr = float(cfg_p3.get("obs_noise_wrist_rot_rad", 0.01))

        self.active_u_lo: list[float] = []
        self.active_u_hi: list[float] = []

        # Precomputed vectorized index lists (eliminates per-joint Python loops on hot GPU path!)
        self._active_pose_entries: list[dict] = []
        sc_q_idx: list[int] = []
        sc_enc_idx: list[int] = []
        sc_act_idx: list[int] = []
        sc_lo: list[float] = []
        sc_hi: list[float] = []
        sc_lim: list[bool] = []
        sc_names: list[str] = []

        for jn, jc in zip(bundle.joint_names, bundle.joint_controls):
            sq, eq = bundle.joint_layout_q[jn]
            sv, ev = bundle.joint_layout_v[jn]
            is_act = jn in active_set
            is_pose = jc == "pose"
            entry = {
                "name": jn,
                "control": jc,
                "active": is_act,
                "is_pose": is_pose,
                "q_s": sq,
                "q_e": eq,
                "v_s": sv,
                "v_e": ev,
                "enc_s": enc_dim if is_act else -1,
                "enc_w": (9 if is_pose else 1) if is_act else 0,
                "act_s": act_dim if is_act else -1,
                "act_w": (6 if is_pose else 1) if is_act else 0,
            }
            self.joint_entries.append(entry)
            if is_act:
                if is_pose:
                    self._active_pose_entries.append(entry)
                    enc_dim += 9
                    act_dim += 6
                    res_scales.extend([rwp] * 3 + [rwr] * 3)
                    smooth_scales.extend([sm_wp] * 3 + [sm_wr] * 3)
                    noise_scales_q.extend([nwp] * 3 + [nwr] * 6)
                    self.active_u_lo.extend([-1e6] * 6)
                    self.active_u_hi.extend([1e6] * 6)
                else:
                    lo, hi = bundle.ctrl_range[jn]
                    lim = bool(bundle.ctrl_limited[jn])
                    if not lim:
                        lo, hi = -1e6, 1e6
                    sc_q_idx.append(sq)
                    sc_enc_idx.append(entry["enc_s"])
                    sc_act_idx.append(entry["act_s"])
                    sc_lo.append(float(lo))
                    sc_hi.append(float(hi))
                    sc_lim.append(lim)
                    sc_names.append(jn)
                    enc_dim += 1
                    act_dim += 1
                    res_scales.append(rf if jn in active_fingers else ra)
                    smooth_scales.append(sm_f)
                    noise_scales_q.append(nf)
                    self.active_u_lo.append(lo)
                    self.active_u_hi.append(hi)

        self.enc_dim = enc_dim
        self.action_dim = act_dim
        self.res_scales = torch.tensor(res_scales, dtype=torch.float32, device=self.device)
        self.smooth_scales = torch.tensor(smooth_scales, dtype=torch.float32, device=self.device)
        self.noise_scales_q = torch.tensor(noise_scales_q, dtype=torch.float32, device=self.device)

        self._sc_names = sc_names
        self._sc_q_idx = torch.tensor(sc_q_idx, dtype=torch.long, device=self.device)
        self._sc_enc_idx = torch.tensor(sc_enc_idx, dtype=torch.long, device=self.device)
        self._sc_act_idx = torch.tensor(sc_act_idx, dtype=torch.long, device=self.device)
        self._sc_lo = torch.tensor(sc_lo, dtype=torch.float32, device=self.device)
        self._sc_hi = torch.tensor(sc_hi, dtype=torch.float32, device=self.device)
        self._sc_lim = torch.tensor(sc_lim, dtype=torch.bool, device=self.device)
        self._has_any_sc_lim = any(sc_lim)

        n_parts = len(bundle.part_order)
        n_obj_j = len(bundle.object_joints)
        self.obj_enc_dim = n_parts * 9 + n_obj_j

        nop = float(cfg_p3.get("obs_noise_obj_pos_m", 0.002))
        nor = float(cfg_p3.get("obs_noise_obj_rot_rad", 0.01))
        noh = float(cfg_p3.get("obs_noise_obj_hinge_rad", 0.01))
        obj_noise = []
        for _ in range(n_parts):
            obj_noise.extend([nop] * 3 + [nor] * 6)
        obj_noise.extend([noh] * n_obj_j)
        self.noise_scales_obj = torch.tensor(obj_noise, dtype=torch.float32, device=self.device)

        # Total actor obs dim = 3 * obj_enc + 6 * robot_enc + 1
        self.actor_obs_dim = 3 * self.obj_enc_dim + 6 * self.enc_dim + 1
        self.use_voc_obs = bool(cfg_p3.get("ablations", {}).get("voc_curriculum", False))
        self.critic_obs_dim = self.actor_obs_dim + (1 if self.use_voc_obs else 0)

        self.actor_obs_noise = torch.cat(
            [
                self.noise_scales_obj,  # obj t
                self.noise_scales_obj,  # obj t-1
                self.noise_scales_q,    # robot t
                self.noise_scales_q,    # robot t-1
                torch.zeros(self.enc_dim + self.obj_enc_dim, device=self.device),  # ref t+1 (clean)
                torch.zeros(self.enc_dim, device=self.device),                     # a_ref t (clean)
                torch.zeros(2 * self.enc_dim, device=self.device),                 # prev actions (clean)
                torch.zeros(1, device=self.device),                                # phase (clean)
            ],
            dim=0,
        )

    def encode_robot_q(self, robot_q: torch.Tensor) -> torch.Tensor:
        """Vectorized encoding of robot_q (..., robot_q_dim) -> (..., enc_dim)."""
        out = torch.empty((*robot_q.shape[:-1], self.enc_dim), dtype=robot_q.dtype, device=robot_q.device)
        if self._sc_q_idx.numel() > 0:
            out[..., self._sc_enc_idx] = robot_q[..., self._sc_q_idx]
        for e in self._active_pose_entries:
            qs = e["q_s"]
            es = e["enc_s"]
            out[..., es : es + 3] = robot_q[..., qs : qs + 3]
            out[..., es + 3 : es + 9] = quat_to_rot6d(robot_q[..., qs + 3 : qs + 7])
        return out

    def encode_robot_from_sim_qpos(
        self,
        sim_qpos: torch.Tensor,
        sim_sc_qpos_idx: torch.Tensor,
        sim_pose_entries: list[tuple[int, int]],
    ) -> torch.Tensor:
        """Directly encode active joints from (possibly pruned) sim_qpos (N, nq) -> (N, enc_dim)."""
        out = torch.empty((sim_qpos.shape[0], self.enc_dim), dtype=sim_qpos.dtype, device=sim_qpos.device)
        if sim_sc_qpos_idx.numel() > 0:
            out[:, self._sc_enc_idx] = sim_qpos[:, sim_sc_qpos_idx]
        for qa, es in sim_pose_entries:
            out[:, es : es + 3] = sim_qpos[:, qa : qa + 3]
            out[:, es + 3 : es + 9] = quat_to_rot6d(sim_qpos[:, qa + 3 : qa + 7])
        return out

    def encode_object_state(
        self, part_pos: torch.Tensor, part_quat: torch.Tensor, obj_joints: torch.Tensor
    ) -> torch.Tensor:
        """Encode (..., P, 3), (..., P, 4), (..., J) -> (..., obj_enc_dim)."""
        P = part_pos.shape[-2]
        r6 = quat_to_rot6d(part_quat)  # (..., P, 6)
        pose_enc = torch.cat([part_pos, r6], dim=-1).reshape(*part_pos.shape[:-2], P * 9)
        if obj_joints.shape[-1] > 0:
            return torch.cat([pose_enc, obj_joints], dim=-1)
        return pose_enc

    def apply_residual(self, base_u: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Vectorized Eq. (8): a_t = clip(a_ref_t + S_Delta * z_t, u_min, u_max) on SE(3) x R^m."""
        delta = z * self.res_scales
        out = base_u.clone()
        if self._sc_q_idx.numel() > 0:
            val = base_u[..., self._sc_q_idx] + delta[..., self._sc_act_idx]
            if self._has_any_sc_lim:
                val = torch.where(self._sc_lim, val.clamp(self._sc_lo, self._sc_hi), val)
            out[..., self._sc_q_idx] = val
        for e in self._active_pose_entries:
            qs = e["q_s"]
            as_ = e["act_s"]
            out[..., qs : qs + 3] = base_u[..., qs : qs + 3] + delta[..., as_ : as_ + 3]
            step_q = rotvec_to_quat(delta[..., as_ + 3 : as_ + 6])
            out[..., qs + 3 : qs + 7] = quat_normalize(quat_mul(base_u[..., qs + 3 : qs + 7], step_q))
        return out

    def tangent_action_diff(self, u_a: torch.Tensor, u_b: torch.Tensor) -> torch.Tensor:
        """Vectorized active-joint tangent difference (u_a - u_b) in R^action_dim."""
        out = torch.empty((*u_a.shape[:-1], self.action_dim), dtype=u_a.dtype, device=u_a.device)
        if self._sc_q_idx.numel() > 0:
            out[..., self._sc_act_idx] = u_a[..., self._sc_q_idx] - u_b[..., self._sc_q_idx]
        for e in self._active_pose_entries:
            qs = e["q_s"]
            as_ = e["act_s"]
            out[..., as_ : as_ + 3] = u_a[..., qs : qs + 3] - u_b[..., qs : qs + 3]
            rel = quat_mul(quat_conj(u_b[..., qs + 3 : qs + 7]), u_a[..., qs + 3 : qs + 7])
            out[..., as_ + 3 : as_ + 6] = quat_to_rotvec(rel)
        return out

    def build_observations(
        self,
        obj_enc_curr: torch.Tensor,
        obj_enc_prev: torch.Tensor,
        rob_enc_curr: torch.Tensor,
        rob_enc_prev: torch.Tensor,
        rob_ref_next_enc: torch.Tensor,
        obj_ref_next_enc: torch.Tensor,
        a_ref_curr_enc: torch.Tensor,
        act_prev1_enc: torch.Tensor,
        act_prev2_enc: torch.Tensor,
        phase: torch.Tensor,
        voc_scale: torch.Tensor | None = None,
        add_noise: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build (actor_obs, critic_obs) matching Appendix C-B exactly."""
        clean = torch.cat(
            [
                obj_enc_curr,
                obj_enc_prev,
                rob_enc_curr,
                rob_enc_prev,
                rob_ref_next_enc,
                obj_ref_next_enc,
                a_ref_curr_enc,
                act_prev1_enc,
                act_prev2_enc,
                phase,
            ],
            dim=-1,
        )
        if add_noise:
            actor_obs = clean + torch.randn_like(clean) * self.actor_obs_noise
        else:
            actor_obs = clean
        if self.use_voc_obs:
            if voc_scale is None:
                vs = torch.zeros((*clean.shape[:-1], 1), dtype=clean.dtype, device=clean.device)
            else:
                vs = voc_scale.reshape(*clean.shape[:-1], 1).to(clean.dtype)
            critic_obs = torch.cat([clean, vs], dim=-1)
        else:
            critic_obs = clean
        return actor_obs, critic_obs
