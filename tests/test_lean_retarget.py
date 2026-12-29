"""Comprehensive test suite verifying all designs and features of LeanRetarget."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from lean_retarget.action.inverse_dynamics import compute_inverse_dynamics_init
from lean_retarget.action.retargeter import evaluate_command_tracking_error, run_phase2
from lean_retarget.action.servo_dynamics import make_collision_disabled_model
from lean_retarget.config import load_config
from lean_retarget.interaction.ablations import VOCCurriculum, WrenchSupportComputer
from lean_retarget.interaction.env import LeanRetargetVecEnv
from lean_retarget.interaction.flash_sac import FlashSACAgent
from lean_retarget.interaction.rewards import compute_object_centric_reward
from lean_retarget.interaction.sampler import SuperMimicEpisodeSampler
from lean_retarget.kinematic.baselines import analyze_interaction_mesh_weight_jumps
from lean_retarget.kinematic.retargeter import run_phase1
from lean_retarget.math_utils import (
    np_quat_angle,
    np_quat_mul,
    np_quat_to_rotvec,
    np_rotvec_to_quat,
    quat_angle,
    quat_to_rot6d,
    rotvec_to_quat,
)
from lean_retarget.robot_model import BatchedRobotKinematics
from lean_retarget.task_io import load_task_bundle

RUNS_ROOT = Path(os.environ.get("LEAN_RETARGET_RUNS", "./runs"))
TACO_TASK = RUNS_ROOT / "tasks" / "taco_seq_20230930_121"
TACO_P1 = RUNS_ROOT / "taco_seq_20230930_121" / "phase1"
TACO_P2 = RUNS_ROOT / "taco_seq_20230930_121" / "phase2"


def test_math_se3_and_fk_jacobian():
    rng = np.random.default_rng(7)
    rv = rng.normal(scale=0.6, size=(32, 3))
    q = np_rotvec_to_quat(rv)
    rv_back = np_quat_to_rotvec(q)
    assert np.allclose(rv, rv_back, atol=1e-6)

    q_t = rotvec_to_quat(torch.tensor(rv, dtype=torch.float32))
    r6 = quat_to_rot6d(q_t)
    assert r6.shape == (32, 6)
    assert torch.allclose(quat_angle(q_t, q_t), torch.zeros(32), atol=1e-5)

    bundle = load_task_bundle(TACO_TASK)
    fk = BatchedRobotKinematics(bundle, device="cuda")
    q_rob = bundle.parked_robot_q.copy()
    q_rob_t = torch.tensor(q_rob, dtype=torch.float32, device="cuda")
    pos_gpu, _ = fk.forward_kinematics(q_rob_t)
    d = mujoco.MjData(bundle.model)
    d.qpos[:] = bundle.model.qpos0
    d.qpos[bundle.robot_qpos_indices] = q_rob
    mujoco.mj_kinematics(bundle.model, d)
    err = max(np.linalg.norm(pos_gpu[bid].cpu().numpy() - d.xpos[bid]) for bid in fk.fk_bodies)
    assert err < 1e-5


def test_phase1_baselines_and_weight_jumps(tmp_path):
    bundle = load_task_bundle(TACO_TASK)
    # Test Appendix A-A.4 interaction-mesh connectivity weight jump diagnostic (on 30 Hz subset for speed)
    demo_30 = bundle.resample_reference(30.0)
    demo_short = {
        k: (
            {sk: sv[:15] for sk, sv in v.items()} if isinstance(v, dict)
            else (v[:15] if isinstance(v, np.ndarray) else v)
        )
        for k, v in demo_30.items()
    }
    jump_stats = analyze_interaction_mesh_weight_jumps(bundle, demo_short, mode="regrind")
    assert jump_stats["total_stable_tip_steps"] >= 0
    assert jump_stats["max_alpha_jump"] >= 0.0

    # Smoke-test all 3 Phase 1 ablation retargeters on a 10-frame clip (resample_hz=15 -> 100 frames? use 5 Hz!)
    for method in ("flashchord", "regrind", "toporetarget"):
        cfg = load_config(overrides=[{
            "phase1": {
                "method": method,
                "resample_hz": 5.0,
                "output_hz": 5.0,
                "first_frame_iters_stage1": 4,
                "first_frame_iters_stage2": 4,
                "whole_traj_iters": 1,
                "admm_iters": 20,
            }
        }])
        stats = run_phase1(bundle, cfg, tmp_path / f"p1_{method}")
        assert stats["method"] == method
        assert (tmp_path / f"p1_{method}" / "kin_ref.npz").exists()


def test_phase2_table2_verified():
    assert (TACO_P2 / "action_stats.json").exists(), "Run Phase 2 first"
    stats = json.loads((TACO_P2 / "action_stats.json").read_text())
    t2 = stats["table2"]
    assert t2["q_ref_t"]["fingertip_mean_mm"] > t2["inverse_dynamics"]["fingertip_mean_mm"]
    assert t2["id_plus_ilqr"]["fingertip_mean_mm"] <= 1.5, f"iLQR error too high: {t2}"
    assert t2["id_plus_ilqr"]["wrist_rot_mean_deg"] < t2["inverse_dynamics"]["wrist_rot_mean_deg"]
    assert t2["id_plus_ilqr"]["wrist_rot_mean_deg"] <= 0.65, f"iLQR wrist rot too high: {t2}"


def test_flashsac_zero_mean_init_ema_and_sampler():
    cfg = load_config()
    agent = FlashSACAgent(64, 64, 28, cfg["phase3"]["algo"], device="cuda")
    obs = torch.randn(32, 64, device="cuda")
    # Appendix C-A: zero mean for EVERY state at init, small std!
    with torch.no_grad():
        h = agent.actor.encode(obs, training=False)
        mean, std = agent.actor.predictor.get_mean_and_std(h)
    assert mean.abs().max().item() < 1e-6, f"Expected exact zero mean at init, got {mean.abs().max().item()}"
    init_std = float(cfg["phase3"]["algo"]["init_policy_std"])
    assert abs(std.mean().item() - init_std) < 0.01

    # Verify SuperMimic return-based sampling biases toward low-return bins
    sampler = SuperMimicEpisodeSampler(
        num_frames=180, control_dt=1.0 / 30.0, num_envs=128, device="cuda"
    )
    assert sampler.num_bins == 6
    # Assign high return to bins 1..5, low return to bin 0
    sampler.bin_return_ema[:] = torch.tensor([0.1, 10.0, 10.0, 10.0, 10.0, 10.0], device="cuda")
    sampler.bin_seen[:] = True
    sampler.g_max_ema.fill_(10.0)
    probs = sampler.get_sampling_probs()
    assert probs[0] > probs[1] * 2.0, f"Low-return bin should have much higher prob: {probs}"

    # Verify per-object exponential kernel averaging (Appendix C-C)
    d = torch.tensor([[0.0, 0.05]], device="cuda")
    z = torch.zeros_like(d)
    r, terms = compute_object_centric_reward(
        d, z, torch.zeros(1, device="cuda"), z, z, torch.zeros(1, device="cuda"),
        torch.zeros(1, dtype=torch.bool, device="cuda"), 1.0 / 30.0, cfg["phase3"]["reward"],
    )
    expected_r_pos = 0.5 * (1.0 + math.exp(-0.05 / cfg["phase3"]["reward"]["scale_pos_m"]))
    assert abs(terms["r_pos"].item() - expected_r_pos) < 1e-5


@pytest.mark.parametrize(
    "ab_overrides",
    [
        {"use_action_ref": False},
        {"hand_tracking_rewards": True},
        {"contact_reward": True},
        {"voc_curriculum": True},
        {"voc_curriculum": True, "hand_tracking_rewards": True, "contact_reward": True},
    ],
)
def test_phase3_ablation_modes_gpu_smoke(ab_overrides):
    bundle = load_task_bundle(TACO_TASK)
    cfg = load_config(overrides=[{"phase3": {"num_envs": 32, "algo": {"replay_capacity": 4096}, "ablations": ab_overrides}}])
    env = LeanRetargetVecEnv(bundle, TACO_P2 / "action_ref.npz", cfg["phase3"], device="cuda")
    agent = FlashSACAgent(env.enc.actor_obs_dim, env.enc.critic_obs_dim, env.enc.action_dim, cfg["phase3"]["algo"], device="cuda")
    a_obs, c_obs = env.reset_all()
    assert torch.isfinite(a_obs).all() and torch.isfinite(c_obs).all()
    if ab_overrides.get("voc_curriculum"):
        assert env.enc.critic_obs_dim == env.enc.actor_obs_dim + 1
    for step_i in range(4):
        env.set_iteration(step_i * 500)
        z = agent.act_collect(a_obs)
        na, nc, rew, df, tr, info = env.step(z)
        assert torch.isfinite(rew).all() and torch.isfinite(na).all()
        a_obs, c_obs = info["post_reset_a_obs"], info["post_reset_c_obs"]
    # Also test unassisted validation runs cleanly
    val = env.evaluate_policy(agent.actor_ema, num_rollouts=8)
    assert 0.0 <= val["auc10_all_pct"] <= 100.0


def test_single_hand_and_articulated_object_generality(tmp_path):
    """Verify full pipeline generality on (1) single-hand left-only task and (2) articulated hinged-object task."""
    # --- 1. Single-hand (left only, like DexterHand) derived from TACO task ---
    single_dir = tmp_path / "single_hand_task"
    shutil.copytree(TACO_TASK, single_dir)
    # Remove right hand from reference.json and task.json (and re-hash demo/task manifests? h2r_io checks sha256!)
    # Use h2r_io directly or re-compute sha256 in demo.json and task.json so h2r_io.load_task validates it strictly!
    import hashlib
    def sha256_file(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    demo_dir = single_dir / "demo"
    ref_json = json.loads((demo_dir / "reference.json").read_text())
    ref_json["task"]["hand_sides"] = ["left"]
    (demo_dir / "reference.json").write_text(json.dumps(ref_json, indent=2))
    ref_npz_d = dict(np.load(demo_dir / "reference.npz", allow_pickle=False))
    ref_npz_d = {k: v for k, v in ref_npz_d.items() if not k.startswith("right_")}
    np.savez(demo_dir / "reference.npz", **ref_npz_d)
    demo_json = json.loads((demo_dir / "demo.json").read_text())
    if "files" in demo_json:
        for rel in list(demo_json["files"].keys()):
            fp = demo_dir / rel
            if fp.exists():
                demo_json["files"][rel] = sha256_file(fp)
    (demo_dir / "demo.json").write_text(json.dumps(demo_json, indent=2))

    task_json = json.loads((single_dir / "task.json").read_text())
    if "hand_sides" in task_json:
        task_json["hand_sides"] = ["left"]
    (single_dir / "task.json").write_text(json.dumps(task_json, indent=2))

    # Load and run abbreviated Phase 1 -> Phase 2 -> Phase 3 smoke test
    b_single = load_task_bundle(single_dir)
    assert b_single.active_sides == ["left"]
    cfg_fast = load_config(overrides=[{
        "phase1": {"resample_hz": 30.0, "output_hz": 30.0, "first_frame_iters_stage1": 6, "first_frame_iters_stage2": 6, "whole_traj_iters": 1, "admm_iters": 20},
        "phase2": {"max_iters": 2, "num_workers": 4},
        "phase3": {"num_envs": 16},
    }])
    # Crop bundle to 15 frames for fast unit test
    b_single.duration_s = 0.5
    s1 = run_phase1(b_single, cfg_fast, tmp_path / "single_p1")
    s2 = run_phase2(b_single, tmp_path / "single_p1/kin_ref.npz", cfg_fast, tmp_path / "single_p2")
    assert s2["table2"]["id_plus_ilqr"]["fingertip_mean_mm"] < 5.0
    env_s = LeanRetargetVecEnv(b_single, tmp_path / "single_p2/action_ref.npz", cfg_fast["phase3"], device="cuda")
    # Single hand action dim should be 28 (6 wrist + 22 fingers), NOT 56!
    assert env_s.enc.action_dim == 28
    ao, co = env_s.reset_all()
    na, nc, rew, df, tr, info = env_s.step(torch.zeros((16, 28), device="cuda"))
    assert torch.isfinite(rew).all()

    # --- 2. Articulated hinged-object (like ARCTIC) ---
    art_dir = tmp_path / "articulated_task"
    shutil.copytree(TACO_TASK, art_dir)
    # Add a hinge child body "object_lid" attached to "object_tool" in scene.xml
    scene_xml = art_dir / "scene.xml"
    tree = ET.parse(scene_xml)
    root = tree.getroot()
    for body in root.iter("body"):
        if body.get("name") == "object_tool":
            lid = ET.SubElement(body, "body", name="object_lid", pos="0 0 0.05")
            ET.SubElement(lid, "inertial", pos="0 0 0.02", mass="0.05", diaginertia="1e-4 1e-4 1e-4")
            ET.SubElement(lid, "joint", name="object_hinge", type="hinge", axis="0 1 0", range="0 1.57", limited="true")
            ET.SubElement(lid, "geom", name="lid_geom", type="box", size="0.03 0.03 0.005", contype="1", conaffinity="1")
            break
    tree.write(scene_xml, encoding="unicode")

    # Update reference.npz, reference.json, scene.json, demo.json, task.json
    ad = art_dir / "demo"
    arrs = dict(np.load(ad / "reference.npz"))
    T_r = arrs["part_pos_m"].shape[0]
    lid_pos = arrs["part_pos_m"][:, 0:1, :] + np.array([[[0.0, 0.0, 0.05]]])
    lid_quat = arrs["part_quat_wxyz"][:, 0:1, :].copy()
    arrs["part_pos_m"] = np.concatenate([arrs["part_pos_m"], lid_pos], axis=1)
    arrs["part_quat_wxyz"] = np.concatenate([arrs["part_quat_wxyz"], lid_quat], axis=1)
    arrs["joint_hinge_rad"] = np.linspace(0.0, 0.8, T_r, dtype=np.float32)
    np.savez(ad / "reference.npz", **arrs)

    rj = json.loads((ad / "reference.json").read_text())
    rj["object_geometry"]["part_order"].append("lid")
    (ad / "reference.json").write_text(json.dumps(rj, indent=2))

    sj = json.loads((ad / "scene.json").read_text())
    sj["scoring_parts"].append("lid")
    sj["interaction_objects"]["tool"]["parts"]["lid"] = "object_lid"
    sj["interaction_objects"]["tool"]["joints"] = {
        "hinge": {
            "parent": "tool",
            "child": "lid",
            "mjcf_name": "object_hinge",
            "reference_key": "joint_hinge_rad",
        }
    }
    (ad / "scene.json").write_text(json.dumps(sj, indent=2))

    # Re-seal demo_id & scene_sha256 in task.json using h2r_io so load_task validates strictly
    import h2r_io
    from h2r_io.files import content_hash, sha256, text_hash
    from h2r_io.task import _portable

    dj = json.loads((ad / "demo.json").read_text())
    if "files" in dj:
        for rel in list(dj["files"].keys()):
            fp = ad / rel
            if fp.exists():
                dj["files"][rel] = sha256_file(fp)
    (ad / "demo.json").write_text(json.dumps(dj, indent=2))
    demo_art = h2r_io.load_demo(ad)

    # Also patch compiled.xml if present (or re-save compiled xml via MuJoCo)
    compiled_xml = art_dir / "compiled.xml"
    if compiled_xml.exists():
        m_tmp = mujoco.MjModel.from_xml_path(str(scene_xml))
        mujoco.mj_saveLastXML(str(compiled_xml), m_tmp)

    tj = json.loads((art_dir / "task.json").read_text())
    tj["demo"]["demo_id"] = demo_art.demo_id
    tj["scene_sha256"] = text_hash(_portable(scene_xml.read_text(), demo=tj["demo"]["path"], robot=tj["robot"]["path"]))
    if compiled_xml.exists():
        tj["compiled_sha256"] = sha256(compiled_xml)
    if "object_binding" in tj:
        tj["object_binding"]["parts"]["lid"] = "object_lid"
        tj["object_binding"]["scoring_parts"].append("lid")
        tj["object_binding"]["joints"]["hinge"] = "object_hinge"
    (art_dir / "task.json").write_text(json.dumps(tj, indent=2))

    b_art = load_task_bundle(art_dir)
    assert len(b_art.object_joints) == 1
    assert b_art.object_joints[0].mjcf_name == "object_hinge"
    b_art.duration_s = 0.5
    run_phase1(b_art, cfg_fast, tmp_path / "art_p1")
    run_phase2(b_art, tmp_path / "art_p1/kin_ref.npz", cfg_fast, tmp_path / "art_p2")
    cfg_art_voc = load_config(overrides=[{"phase3": {"num_envs": 16, "ablations": {"voc_curriculum": True}}}])
    env_a = LeanRetargetVecEnv(b_art, tmp_path / "art_p2/action_ref.npz", cfg_art_voc["phase3"], device="cuda")
    ao, co = env_a.reset_all()
    na, nc, rew, df, tr, info = env_a.step(torch.zeros((16, env_a.enc.action_dim), device="cuda"))
    assert torch.isfinite(rew).all()


def test_arm_mounted_position_control_path(tmp_path: Path):
    """Verify arm-mounted (arm_control='position') kinematic/action/obs generality."""
    from lean_retarget.interaction.obs import RobotEncoding
    from lean_retarget.robot_model import BatchedRobotKinematics, SHARPA_KEYPOINT_BODIES
    from lean_retarget.task_io import HandSpec, ObjectPartSpec, TaskBundle

    # Build child keypoint bodies matching SHARPA_KEYPOINT_BODIES under left_hand_C_MC
    extra_bodies = []
    seen = {"left_hand_C_MC", "left_index_PP"}
    for idx_k, tmpl in enumerate(SHARPA_KEYPOINT_BODIES):
        bn = tmpl.format(side="left")
        if bn in seen:
            continue
        seen.add(bn)
        extra_bodies.append(
            f'<body name="{bn}" pos="{0.02 + 0.005 * idx_k:.4f} 0 0">'
            f'<geom type="sphere" size="0.004" mass="0.005"/></body>'
        )
    extra_xml = "\n                  ".join(extra_bodies)

    xml = f"""
    <mujoco model="arm_hand_test">
      <option timestep="0.0033333333333333335"/>
      <worldbody>
        <body name="table" pos="0 0 0"><geom type="box" size="1 1 0.01"/></body>
        <body name="obj" pos="0.4 0 0.5"><freejoint name="obj_free"/><geom type="box" size="0.03 0.03 0.03" mass="0.1"/></body>
        <body name="arm_base" pos="0 0 0.4">
          <body name="a1" pos="0 0 0"><inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/><joint name="left_arm_j1" type="hinge" axis="0 0 1" range="-3 3"/>
            <body name="a2" pos="0.2 0 0"><inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/><joint name="left_arm_j2" type="hinge" axis="0 1 0" range="-3 3"/>
              <body name="a3" pos="0.2 0 0"><inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/><joint name="left_arm_j3" type="hinge" axis="0 1 0" range="-3 3"/>
                <body name="left_hand_C_MC" pos="0.1 0 0"><joint name="left_arm_j4" type="hinge" axis="1 0 0" range="-3 3"/>
                  <geom type="sphere" size="0.02" mass="0.2"/>
                  <body name="left_index_PP" pos="0.05 0 0"><joint name="left_index_j1" type="hinge" axis="0 1 0" range="0 1.5"/>
                    <geom type="capsule" fromto="0 0 0 0.04 0 0" size="0.008" mass="0.02"/>
                  </body>
                  {extra_xml}
                </body>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position name="act_a1" joint="left_arm_j1" kp="100" ctrlrange="-3 3" ctrllimited="true"/>
        <position name="act_a2" joint="left_arm_j2" kp="100" ctrlrange="-3 3" ctrllimited="true"/>
        <position name="act_a3" joint="left_arm_j3" kp="100" ctrlrange="-3 3" ctrllimited="true"/>
        <position name="act_a4" joint="left_arm_j4" kp="50" ctrlrange="-3 3" ctrllimited="true"/>
        <position name="act_f1" joint="left_index_j1" kp="10" ctrlrange="0 1.5" ctrllimited="true"/>
      </actuator>
    </mujoco>
    """
    xml_p = tmp_path / "arm_scene.xml"
    xml_p.write_text(xml)
    model = mujoco.MjModel.from_xml_path(str(xml_p))

    jnames = ["left_arm_j1", "left_arm_j2", "left_arm_j3", "left_arm_j4", "left_index_j1"]
    q_adrs = [int(model.joint(n).qposadr[0]) for n in jnames]
    v_adrs = [int(model.joint(n).dofadr[0]) for n in jnames]
    hs = HandSpec(
        side="left",
        wrist_body="left_hand_C_MC",
        wrist_frame_in_body=np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        arm_joints=jnames[:4],
        arm_control="position",
        finger_joints=jnames[4:],
        finger_control="position",
        pose_servo_gains=None,
        pose_servo_body=None,
        mano_axes_in_wrist=np.eye(3, dtype=np.float64),
        arm_qpos_adr=q_adrs[:4],
        arm_qvel_adr=v_adrs[:4],
        finger_qpos_adr=q_adrs[4:],
        finger_qvel_adr=v_adrs[4:],
        arm_act_ids=[0, 1, 2, 3],
        finger_act_ids=[4],
    )
    bid_obj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obj")
    bundle = TaskBundle(
        task_dir=tmp_path,
        task=None,
        model=model,
        scene_xml_path=xml_p,
        dataset="synthetic",
        profile="arm_test",
        duration_s=0.1,
        reference_hz=30.0,
        physics_dt=float(model.opt.timestep),
        active_sides=["left"],
        all_sides=["left"],
        hands={"left": hs},
        joint_names=jnames,
        joint_controls=["position"] * 5,
        joint_layout_q={n: (i, i + 1) for i, n in enumerate(jnames)},
        joint_layout_v={n: (i, i + 1) for i, n in enumerate(jnames)},
        robot_q_dim=5,
        robot_v_dim=5,
        robot_qpos_indices=np.asarray(q_adrs, dtype=int),
        robot_qvel_indices=np.asarray(v_adrs, dtype=int),
        ctrl_range={n: (-3.0, 3.0) if "arm" in n else (0.0, 1.5) for n in jnames},
        ctrl_limited={n: True for n in jnames},
        part_order=["obj"],
        scoring_parts=["obj"],
        parts={"obj": ObjectPartSpec("obj", "obj", bid_obj, True, True, "obj", np.zeros((128, 3)), 0.1)},
        object_roots=["obj"],
        object_root_body_names=["obj"],
        object_root_body_ids=[bid_obj],
        object_root_qpos_adr=[int(model.joint("obj_free").qposadr[0])],
        object_root_qvel_adr=[int(model.joint("obj_free").dofadr[0])],
        object_groups={"obj": ["obj"]},
        object_joints=[],
        table_body_id=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table"),
        table_pos_m=np.array([0.0, 0.0, 0.0]),
        ref_time_s=np.linspace(0.0, 0.1, 4),
        ref_part_pos=np.tile(np.array([[[0.4, 0.0, 0.5]]]), (4, 1, 1)),
        ref_part_quat=np.tile(np.array([[[1.0, 0.0, 0.0, 0.0]]]), (4, 1, 1)),
        ref_obj_joints=np.zeros((4, 0)),
        ref_mano_joints={"left": np.zeros((4, 21, 3))},
        ref_mano_tips={"left": np.zeros((4, 5, 3))},
        ref_mano_wrist_quat={"left": np.tile(np.array([[1.0, 0.0, 0.0, 0.0]]), (4, 1))},
        ref_mano_verts={},
        ref_mano_faces={},
        parked_robot_q=np.zeros(5, dtype=np.float64),
        eval_surface_points={"obj": np.zeros((128, 3))},
    )
    cfg = load_config()
    enc = RobotEncoding(bundle, cfg["phase3"], device="cpu")
    assert enc.action_dim == 5
    assert enc.enc_dim == 5
    z = torch.ones((2, 5))
    u = enc.apply_residual(torch.zeros((2, 5)), z)
    assert torch.allclose(u[:, :4], torch.full((2, 4), cfg["phase3"]["residual_arm_rad"]))
    assert torch.allclose(u[:, 4:], torch.full((2, 1), cfg["phase3"]["residual_finger_rad"]))
    rk = BatchedRobotKinematics(bundle, device="cpu")
    kp_pos, kp_jac, wq, wj = rk.compute_points_and_jacobians(torch.zeros((1, 5)))
    assert kp_pos["left"].shape == (1, 21, 3)
    assert kp_jac["left"].shape == (1, 21, 3, 5)
    assert torch.isfinite(kp_jac["left"]).all() and torch.isfinite(wj["left"]).all()


def test_wave3_audit_regressions(tmp_path: Path):
    """Regression suite locking in all critical Wave 3 multi-agent audit fixes."""
    from lean_retarget.action.ilqr import _so3_inv_right_jacobian
    from lean_retarget.cli import _parse_overrides
    from lean_retarget.eval.runner import _aggregate_seed_scores
    from lean_retarget.kinematic.collision import CollisionChecker

    # 1. CLI list/dict/null override parsing
    ov = _parse_overrides(["phase3.ablations.voc_scales=[1.0, 0.5, 0.0]", "phase3.dr.enabled=false"])
    assert ov[0]["phase3"]["ablations"]["voc_scales"] == [1.0, 0.5, 0.0]
    assert ov[1]["phase3"]["dr"]["enabled"] is False

    # 2. Exact SO(3) inverse right Jacobian vs numerical finite difference
    phi = np.array([0.25, -0.4, 0.15], dtype=np.float64)
    q0 = np_rotvec_to_quat(np.array([0.3, 0.1, -0.2]))
    q1 = np_quat_mul(q0, np_rotvec_to_quat(phi))
    Jr_inv = _so3_inv_right_jacobian(phi)
    fd = np.zeros((3, 3), dtype=np.float64)
    eps = 1e-6
    for j in range(3):
        d = np.zeros(3)
        d[j] = eps
        qp = np_quat_mul(q1, np_rotvec_to_quat(d))
        qm = np_quat_mul(q1, np_rotvec_to_quat(-d))
        from lean_retarget.math_utils import np_quat_conj
        fd[:, j] = (np_quat_to_rotvec(np_quat_mul(np_quat_conj(q0), qp)) - np_quat_to_rotvec(np_quat_mul(np_quat_conj(q0), qm))) / (2 * eps)
    assert np.allclose(Jr_inv, fd, atol=1e-6)

    # 3. Official h2r-bench aggregation excludes SR-Obj-Max-failed seeds from surface_position_error_cm
    sc_dir = tmp_path / "score"
    (sc_dir / "seed-0").mkdir(parents=True)
    (sc_dir / "seed-1").mkdir(parents=True)
    (sc_dir / "seed-0" / "metrics.json").write_text(json.dumps({
        "success": True,
        "complete_valid_rollout": True,
        "metrics": {
            "success_rate_pct": {"value": 100.0},
            "surface_position_error_cm": {"value": 1.2},
            "add_auc_10_pct": {"value": 88.0},
        }
    }))
    (sc_dir / "seed-1" / "metrics.json").write_text(json.dumps({
        "success": False,
        "complete_valid_rollout": True,
        "metrics": {
            "success_rate_pct": {"value": 0.0},
            "surface_position_error_cm": {"value": 9.8},
            "add_auc_10_pct": {"value": 20.0},
        }
    }))
    agg = _aggregate_seed_scores(sc_dir, tmp_path / "rollout")
    assert abs(agg["mean"]["surface_position_error_cm"] - 1.2) < 1e-6
    assert abs(agg["mean"]["add_auc_10_all_pct"] - 54.0) < 1e-6
    assert abs(agg["mean"]["add_auc_10_success_pct"] - 88.0) < 1e-6

    # 3b. Passing ablation YAML to load_config(config_path=...) preserves default.yaml base
    from lean_retarget.config import PACKAGE_ROOT
    cfg_voc = load_config(PACKAGE_ROOT / "configs" / "ablations" / "add_voc.yaml")
    assert cfg_voc["phase3"]["ablations"]["voc_curriculum"] is True
    assert "algo" in cfg_voc["phase3"] and "phase1" in cfg_voc

    # 4. Under-table tunneling detection in CollisionChecker
    bundle = load_task_bundle(TACO_TASK)
    fk = BatchedRobotKinematics(bundle, device="cpu")
    checker = CollisionChecker(bundle, fk, num_workers=1)
    q_under = bundle.model.qpos0.copy()
    q_rob = bundle.parked_robot_q.copy()
    sq, _ = bundle.joint_layout_q[bundle.hands["left"].arm_joints[0]]
    # Place left hand directly under table center (table z in [0.73, 0.75])
    tx, ty = float(bundle.table_pos_m[0]), float(bundle.table_pos_m[1])
    q_rob[sq : sq + 3] = [tx, ty, 0.62]
    q_under[bundle.robot_qpos_indices] = q_rob
    assert checker.max_penetration(q_under) > 0.05

    # 5. MJWarp DR derived fields + post-integration kinematics/com_vel exactness on GPU
    cfg = load_config(overrides=[{"phase3": {"num_envs": 4, "algo": {"replay_capacity": 4096}}}])
    env = LeanRetargetVecEnv(bundle, TACO_P2 / "action_ref.npz", cfg["phase3"], device="cuda")
    a_obs, _ = env.reset_all()
    for r_i, g_bids in enumerate(env.obj_group_body_ids):
        if g_bids.numel() == 1:
            bid = int(g_bids[0].item())
            assert torch.allclose(env.body_subtreemass_t[:, bid], env.body_mass_t[:, bid], atol=1e-5)
            assert torch.allclose(
                env.body_invweight0_t[:, bid, 0] * env.obj_mass_scale[:, r_i],
                env.nom_body_invweight0[0, bid, 0].expand(env.num_envs),
                atol=1e-4,
            )
    # Step once and verify xpos matches fresh CPU mj_kinematics on post-integration qpos (< 1e-4 m)!
    env.step(torch.zeros((4, env.enc.action_dim), device="cuda"))
    d_chk = mujoco.MjData(bundle.model)
    d_chk.qpos[:] = env.qpos_t[0].cpu().numpy()
    mujoco.mj_kinematics(bundle.model, d_chk)
    xpos_gpu = env.xpos_t[0, env.part_body_ids].cpu().numpy()
    xpos_cpu = d_chk.xpos[env.part_body_ids.cpu().numpy()]
    assert float(np.max(np.abs(xpos_gpu - xpos_cpu))) < 1e-4

    # 6. FlashSAC replay buffer uses float32 and C51 support has headroom above normalized_g_max
    agent = FlashSACAgent(env.enc.actor_obs_dim, env.enc.critic_obs_dim, env.enc.action_dim, cfg["phase3"]["algo"], device="cuda")
    assert agent.replay.actor_obs.dtype == torch.float32
    assert float(agent.critic.support[-1].item()) >= 9.9



