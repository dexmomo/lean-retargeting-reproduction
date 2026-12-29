"""Official h2r-evaluation-v2 UNIX socket client for LeanRetarget.

Runs deterministic EMA actor inference on CPU with 2 threads (matching Issue #33).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lean_retarget.config import load_config
from lean_retarget.interaction.flash_sac import FlashSACActor
from lean_retarget.interaction.obs import RobotEncoding
from lean_retarget.math_utils import np_quat_normalize
from lean_retarget.task_io import load_task_bundle

PROTOCOL = "h2r-evaluation-v2"


def _send(stream: socket.socket, message: dict[str, Any]) -> None:
    payload = json.dumps(message, allow_nan=False).encode("utf-8")
    stream.sendall(struct.pack(">I", len(payload)) + payload)


def _recv(stream: socket.socket) -> dict[str, Any]:
    def read_n(count: int) -> bytes:
        chunks = []
        got = 0
        while got < count:
            buf = stream.recv(count - got)
            if not buf:
                raise ConnectionError("Evaluation server closed connection")
            chunks.append(buf)
            got += len(buf)
        return b"".join(chunks)

    length = struct.unpack(">I", read_n(4))[0]
    msg = json.loads(read_n(length).decode("utf-8"))
    if msg.get("type") == "error":
        raise RuntimeError(f"Server error: {msg.get('message')}")
    return msg


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class EpisodeHistory:
    def __init__(self, obj_enc0: torch.Tensor, rob_enc0: torch.Tensor, act_enc0: torch.Tensor) -> None:
        self.obj_prev = obj_enc0.clone()
        self.rob_prev = rob_enc0.clone()
        self.act_prev1 = act_enc0.clone()
        self.act_prev2 = act_enc0.clone()
        self.step_idx = 0


def run_eval_client(
    socket_path: str,
    task_dir: str | Path,
    checkpoint_path: str | Path,
    action_ref_path: str | Path,
    config_path: str | Path | None = None,
    method_name: str = "leanretarget",
    cpu_threads: int = 2,
) -> dict[str, Any]:
    """Connect to `h2r-bench evaluate-server` and execute deterministic EMA policy on CPU."""
    torch.set_num_threads(max(1, int(cpu_threads)))
    device = torch.device("cpu")

    ckpt_p = Path(checkpoint_path)
    ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
    cfg = ckpt.get("config") or load_config(config_path)
    cfg_p3 = cfg["phase3"]
    use_action_ref = bool(cfg_p3.get("ablations", {}).get("use_action_ref", True))

    bundle = load_task_bundle(task_dir)
    enc = RobotEncoding(bundle, cfg_p3, device=device)

    arefs_p = Path(action_ref_path).resolve()
    actual_aref_sha = _sha256(arefs_p)
    expected_sha = ckpt.get("action_ref_sha256")
    if expected_sha and actual_aref_sha != expected_sha:
        raise ValueError(
            f"action_ref SHA-256 mismatch! Checkpoint expects {expected_sha[:12]}..., "
            f"but {arefs_p} has {actual_aref_sha[:12]}... (do not mix Phase 1/2 runs with older checkpoints!)"
        )

    arefs = np.load(arefs_p)
    q_ref = torch.tensor(np.asarray(arefs["q_ref_30"], dtype=np.float32), device=device)
    raw_dt = float(arefs["dt_30"])
    if use_action_ref:
        a_ref_raw = torch.tensor(np.asarray(arefs["a_ref"], dtype=np.float32), device=device)
        base_u_ref = a_ref_raw
    else:
        base_u_ref = q_ref[:-1]
    T = q_ref.shape[0]

    demo_30 = bundle.resample_reference(1.0 / raw_dt)
    ref_part_pos = torch.tensor(np.asarray(demo_30["part_pos"], dtype=np.float32), device=device)
    ref_part_quat = torch.tensor(np.asarray(demo_30["part_quat"], dtype=np.float32), device=device)
    ref_obj_j = torch.tensor(np.asarray(demo_30["obj_joints"], dtype=np.float32), device=device)

    rob_ref_enc = enc.encode_robot_q(q_ref)
    obj_ref_enc = enc.encode_object_state(ref_part_pos, ref_part_quat, ref_obj_j)
    base_u_enc = enc.encode_robot_q(base_u_ref)
    T_obj = obj_ref_enc.shape[0]

    # Load EMA actor
    cfg_algo = cfg_p3["algo"]
    actor = FlashSACActor(
        obs_dim=enc.actor_obs_dim,
        action_dim=enc.action_dim,
        hidden_dim=int(cfg_algo.get("actor_hidden_dim", 256)),
        num_blocks=int(cfg_algo.get("actor_num_blocks", 2)),
        init_std=float(cfg_algo.get("init_policy_std", 0.08)),
        log_std_min=float(cfg_algo.get("log_std_min", -5.0)),
        log_std_max=float(cfg_algo.get("log_std_max", -0.5)),
    ).to(device)
    actor_sd = ckpt["agent"]["actor_ema"]
    actor.load_state_dict(actor_sd)
    actor.eval()

    part_bodies = [bundle.parts[p].body_name for p in bundle.part_order]
    part_body_set = {p: bundle.parts[p].body_name for p in bundle.part_order}

    # Initial robot state: collision-free q_ref[0]
    q0_np = q_ref[0].numpy().astype(np.float64)
    for jn, jc in zip(bundle.joint_names, bundle.joint_controls):
        if jc == "pose":
            sq, _ = bundle.joint_layout_q[jn]
            q0_np[sq + 3 : sq + 7] = np_quat_normalize(q0_np[sq + 3 : sq + 7])
    init_targets = bundle.robot_q_dict_from_array(q0_np)

    results: dict[str, Any] = {}
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(socket_path)
        hello = _recv(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"Unsupported protocol: {hello.get('protocol')}")
        server_dt = float(hello.get("dt_s", bundle.physics_dt))
        ticks_per_ctrl = max(1, int(round(raw_dt / server_dt)))
        control_dt = float(ticks_per_ctrl) * server_dt
        j_names = hello["joint_names"]
        j_ctrls = hello["joint_controls"]

        hello_obj_joints = hello.get("object", {}).get("joints", {})
        if isinstance(hello_obj_joints, dict):
            hello_oj_mjcf = list(hello_obj_joints.values())
        else:
            hello_oj_mjcf = [j["mjcf_name"] if isinstance(j, dict) else str(j) for j in hello_obj_joints]
        oj_perm = [hello_oj_mjcf.index(oj.mjcf_name) for oj in bundle.object_joints] if bundle.object_joints else []

        h_q_slices: dict[str, tuple[int, int]] = {}
        hc = 0
        for hn, hctrl in zip(j_names, j_ctrls):
            w = 7 if hctrl == "pose" else 1
            h_q_slices[hn] = (hc, hc + w)
            hc += w

        def parse_robot_q(rq_list: list[float]) -> torch.Tensor:
            out = np.zeros(bundle.robot_q_dim, dtype=np.float32)
            arr = np.asarray(rq_list, dtype=np.float32)
            for jn, jc in zip(bundle.joint_names, bundle.joint_controls):
                sq, eq = bundle.joint_layout_q[jn]
                hs_, he_ = h_q_slices[jn]
                out[sq:eq] = arr[hs_:he_]
            return torch.tensor(out, dtype=torch.float32, device=device)

        def parse_obj_enc(frame: dict[str, Any]) -> torch.Tensor:
            bodies = frame["bodies"]
            pos_list = []
            quat_list = []
            for p in bundle.part_order:
                bname = part_body_set[p]
                bv = bodies[bname]
                pos_list.append(bv[:3])
                quat_list.append(bv[3:7])
            pp = torch.tensor(pos_list, dtype=torch.float32, device=device)
            pq = torch.tensor(quat_list, dtype=torch.float32, device=device)
            oj_raw = frame.get("object_q", [])
            if oj_perm:
                oj = torch.tensor([oj_raw[idx] for idx in oj_perm], dtype=torch.float32, device=device)
            else:
                oj = torch.zeros(0, dtype=torch.float32, device=device)
            return enc.encode_object_state(pp, pq, oj)

        _send(
            stream,
            {
                "type": "start",
                "task_id": hello["task_id"],
                "binding": {
                    "demo_id": hello["demo_id"],
                    "robot_id": hello["robot_id"],
                    "method": method_name,
                    "controller": {
                        "checkpoint": str(ckpt_p),
                        "sha256": _sha256(ckpt_p),
                        "reference": str(arefs_p),
                        "reference_sha256": actual_aref_sha,
                        "completed_iterations": int(ckpt.get("iteration", 0)),
                    },
                },
                "requirements": {
                    "bodies": part_bodies,
                    "contacts": False,
                    "control_dt_s": control_dt,
                },
                "initial_robot": {e["episode_id"]: init_targets for e in hello["episodes"]},
            },
        )

        histories: dict[str, EpisodeHistory] = {}
        frames = _recv(stream)
        while not frames["done"]:
            commands: dict[str, Any] = {}
            for ep in frames["episodes"]:
                if ep["done"]:
                    continue
                eid = ep["episode_id"]
                rq_t = parse_robot_q(ep["robot_q"])
                rob_enc_t = enc.encode_robot_q(rq_t)
                obj_enc_t = parse_obj_enc(ep)

                if eid not in histories:
                    histories[eid] = EpisodeHistory(obj_enc_t, rob_enc_t, base_u_enc[0])
                hist = histories[eid]
                t_idx = min(hist.step_idx, T - 2)
                t_next_rob = min(t_idx + 1, T - 1)
                t_next_obj = min(t_idx + 1, T_obj - 1)
                phase = torch.tensor([float(t_idx) / max(T - 1, 1)], dtype=torch.float32, device=device)

                a_obs, _ = enc.build_observations(
                    obj_enc_t,
                    hist.obj_prev,
                    rob_enc_t,
                    hist.rob_prev,
                    rob_ref_enc[t_next_rob],
                    obj_ref_enc[t_next_obj],
                    base_u_enc[t_idx],
                    hist.act_prev1,
                    hist.act_prev2,
                    phase,
                    voc_scale=None,
                    add_noise=False,
                )
                with torch.no_grad():
                    z = actor.act_deterministic(a_obs.unsqueeze(0)).squeeze(0)
                u_t = enc.apply_residual(base_u_ref[t_idx], z)
                u_enc_t = enc.encode_robot_q(u_t)

                hist.obj_prev = obj_enc_t
                hist.rob_prev = rob_enc_t
                hist.act_prev2 = hist.act_prev1
                hist.act_prev1 = u_enc_t
                hist.step_idx += 1

                u_np = u_t.numpy().astype(np.float64)
                for jn, jc in zip(bundle.joint_names, bundle.joint_controls):
                    if jc == "pose":
                        sq, _ = bundle.joint_layout_q[jn]
                        u_np[sq + 3 : sq + 7] = np_quat_normalize(u_np[sq + 3 : sq + 7])
                commands[eid] = {
                    "tick": ep["tick"],
                    "joint_targets": bundle.robot_q_dict_from_array(u_np),
                }

            _send(stream, {"type": "step", "commands": commands})
            frames = _recv(stream)

        for ep in frames["episodes"]:
            results[ep["episode_id"]] = {
                "seed": ep["seed"],
                "reason": ep.get("reason"),
                "tick": ep.get("tick"),
                "detail": ep.get("detail"),
            }
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--socket", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--action-ref", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--method", default="leanretarget")
    p.add_argument("--cpu-threads", type=int, default=2)
    args = p.parse_args()
    res = run_eval_client(
        args.socket,
        args.task,
        args.checkpoint,
        args.action_ref,
        config_path=args.config,
        method_name=args.method,
        cpu_threads=args.cpu_threads,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
