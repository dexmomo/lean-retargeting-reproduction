"""End-to-end official DexRetargetBench evaluation runner.

Launches `h2r-bench prepare-metrics` (if needed), `h2r-bench evaluate-server`,
connects our CPU EMA policy client (`eval/client.py`), runs official
`h2r-bench score-evaluation`, and aggregates all 10 seeds into `eval_summary.json`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from lean_retarget.eval.client import run_eval_client


_SR_OBJ_SUCCESS_ONLY_METRICS = frozenset(
    {
        "surface_position_error_cm",
        "object_position_error_cm",
        "object_orientation_error_deg",
        "articulation_joint_error_deg",
        "surface_velocity_error_m_s",
    }
)

_COMPLETE_ROLLOUT_ONLY_METRICS = frozenset(
    {
        "fingertip_position_error_cm",
        "wrist_position_error_cm",
        "wrist_orientation_error_deg",
        "hand_keypoint_jerk_m_s3",
        "contact_coverage_rate_pct",
        "contact_chattering_rate_hz",
        "wrist_linear_acceleration_m_s2",
        "wrist_angular_acceleration_rad_s2",
        "finger_joint_acceleration_rad_s2",
        "action_jerk_norm",
    }
)


def _aggregate_seed_scores(score_dir: Path, run_dir: Path) -> dict[str, Any]:
    """Read official `score/seed-*/metrics.json` & `rollout/run.json` matching `h2r_bench.evaluation.aggregate` 1:1."""
    seed_files = sorted(score_dir.glob("seed-*/metrics.json"))
    per_seed: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    all_buckets: dict[str, list[float]] = {}
    succ_buckets: dict[str, list[float]] = {}
    comp_buckets: dict[str, list[float]] = {}
    auc_all_vals: list[float] = []
    auc_succ_vals: list[float] = []

    for sf in seed_files:
        seed_name = sf.parent.name
        data = json.loads(sf.read_text())
        rows.append(data)
        per_seed[seed_name] = {}
        metrics_map = data.get("metrics", {})
        # Official h2r-bench schema uses top-level `"success"` & `"complete_valid_rollout"`
        # (and `metrics["success_rate_pct"]["value"] == 100.0`).
        if "success" in data:
            is_success = bool(data["success"])
        else:
            sr_v = metrics_map.get("success_rate_pct", {}).get("value")
            is_success = bool(sr_v is not None and float(sr_v) >= 100.0 - 1e-6)
        is_complete = bool(data.get("complete_valid_rollout", data.get("continuous", True)))

        for k, v in metrics_map.items():
            if isinstance(v, dict) and "value" in v:
                val = v["value"]
                per_seed[seed_name][k] = val
                if val is not None:
                    fv = float(val)
                    all_buckets.setdefault(k, []).append(fv)
                    if is_success:
                        succ_buckets.setdefault(k, []).append(fv)
                    if is_complete:
                        comp_buckets.setdefault(k, []).append(fv)
        auc_v = metrics_map.get("add_auc_10_pct", {}).get("value")
        auc_all_vals.append(float(auc_v) if auc_v is not None else 0.0)
        if is_success and auc_v is not None:
            auc_succ_vals.append(float(auc_v))

    agg_mean: dict[str, float] = {}
    agg_std: dict[str, float] = {}

    # Delegate directly to official h2r_bench.evaluation.aggregate.summarize_trajectories when available!
    official_used = False
    if rows:
        try:
            from h2r_bench.evaluation.aggregate import summarize_trajectories
            off = summarize_trajectories(rows)
            if isinstance(off, dict):
                m_dict = off.get("metrics", off)
                for k, v in m_dict.items():
                    if isinstance(v, dict) and v.get("mean") is not None:
                        agg_mean[k] = float(v["mean"])
                        agg_std[k] = float(v["std"]) if v.get("std") is not None else 0.0
                        official_used = True
        except Exception:
            official_used = False

    if not official_used:
        for k, all_vals in all_buckets.items():
            if k in _SR_OBJ_SUCCESS_ONLY_METRICS:
                vals = succ_buckets.get(k, [])
            elif k in _COMPLETE_ROLLOUT_ONLY_METRICS:
                vals = comp_buckets.get(k, [])
            else:
                vals = all_vals
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            agg_mean[k] = float(np.mean(arr))
            agg_std[k] = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0

    # Ensure both add_auc_10_all_pct and add_auc_10_success_pct are always explicitly populated
    if auc_all_vals and "add_auc_10_all_pct" not in agg_mean:
        arr_a = np.asarray(auc_all_vals, dtype=np.float64)
        agg_mean["add_auc_10_all_pct"] = float(np.mean(arr_a))
        agg_std["add_auc_10_all_pct"] = float(np.std(arr_a, ddof=1)) if len(arr_a) > 1 else 0.0
    if auc_succ_vals and "add_auc_10_success_pct" not in agg_mean:
        arr_s = np.asarray(auc_succ_vals, dtype=np.float64)
        agg_mean["add_auc_10_success_pct"] = float(np.mean(arr_s))
        agg_std["add_auc_10_success_pct"] = float(np.std(arr_s, ddof=1)) if len(arr_s) > 1 else 0.0

    run_json = run_dir / "run.json"
    timing: dict[str, Any] = {}
    if run_json.exists():
        rj = json.loads(run_json.read_text())
        n_traj = max(1, int(rj.get("num_trajectories", len(seed_files) or 1)))
        dt_s = float(rj.get("dt_s", 1.0 / 300.0))
        end_tick = int(rj.get("end_tick", 1))
        actual_ticks = int(rj.get("physics_ticks", end_tick))
        control_ticks = int(rj.get("control_ticks", max(1, int(round(1.0 / (30.0 * dt_s))))))
        dur_s = max(dt_s * actual_ticks, 1e-6)
        step_wait_s = float(rj.get("controller_step_wait_s", 0.0))
        # Official h2r-bench step-0-excluded formula using controller_wait.npz on 1-trajectory timing runs
        official_ratio = None
        wait_npz = run_dir / "controller_wait.npz"
        if n_traj == 1 and wait_npz.exists():
            try:
                waits = np.asarray(np.load(wait_npz)["wait_s"], dtype=np.float64)
                eff_ticks = max(actual_ticks - min(actual_ticks, control_ticks), 1)
                if len(waits) > 1:
                    official_ratio = float(waits[1:].sum() / (eff_ticks * dt_s))
            except Exception:
                official_ratio = None
        batch_ratio = float(step_wait_s / dur_s)
        per_traj_ratio = float(step_wait_s / (n_traj * dur_s))
        timing = {
            "status": rj.get("status"),
            "backend": rj.get("backend"),
            "training_seed": rj.get("training_seed"),
            "num_trajectories": n_traj,
            "duration_s": dur_s,
            "controller_step_wait_s": step_wait_s,
            "batch_controller_s_per_simulated_s": batch_ratio,
            "online_control_time_ratio": official_ratio if official_ratio is not None else per_traj_ratio,
            "online_control_time_ratio_is_exact_1seed": official_ratio is not None,
            "physics_and_recording_s": float(rj.get("physics_and_recording_s", 0.0)),
            "elapsed_s": float(rj.get("elapsed_s", 0.0)),
        }

    return {
        "num_seeds_scored": len(seed_files),
        "official_aggregator_used": official_used,
        "mean": agg_mean,
        "std": agg_std,
        "timing": timing,
        "per_seed": per_seed,
    }


def run_official_eval(
    task_dir: str | Path,
    checkpoint_path: str | Path,
    action_ref_path: str | Path,
    output_dir: str | Path,
    bench_root: str | Path = os.environ.get("H2R_BENCH_ROOT", "./h2r-bench"),
    seeds: list[int] | None = None,
    backend: str = "mujoco",
    method_name: str = "leanretarget",
    cpu_threads: int = 2,
    timeout_s: float = 180.0,
    spec_dir: str | Path | None = None,
    training_seed: int | None = None,
    render_video: bool = False,
) -> dict[str, Any]:
    """Spawn `h2r-bench evaluate-server`, connect our client, and run `score-evaluation`."""
    task_p = Path(task_dir).resolve()
    ckpt_p = Path(checkpoint_path).resolve()
    aref_p = Path(action_ref_path).resolve()
    out_p = Path(output_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    bench_p = Path(bench_root).resolve()
    eval_seeds = seeds if seeds is not None else list(range(10))

    if training_seed is None:
        import torch
        ckpt_meta = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        training_seed = int(ckpt_meta.get("config", {}).get("seed", 42))

    run_dir = out_p / "rollout"
    score_dir = out_p / "score"
    sock_path = str(Path(tempfile.gettempdir()) / f"lr_eval_{os.getpid()}.sock")
    if os.path.exists(sock_path):
        os.unlink(sock_path)

    py_exe = sys.executable
    h2r_bin = str(Path(py_exe).parent / "h2r-bench")
    if not os.path.exists(h2r_bin):
        h2r_bin = "h2r-bench"

    # Prepare or reuse official sealed metric spec directory (validating task_id!)
    task_id = None
    if (task_p / "task.json").exists():
        task_id = json.loads((task_p / "task.json").read_text()).get("task_id")
    spec_p = Path(spec_dir).resolve() if spec_dir is not None else (task_p.parent / f"{task_p.name}_metric_spec")
    need_prepare = True
    if (spec_p / "metric_spec.json").exists():
        try:
            ms_json = json.loads((spec_p / "metric_spec.json").read_text())
            if task_id is None or ms_json.get("task_id") == task_id:
                need_prepare = False
        except Exception:
            need_prepare = True
    if need_prepare:
        tmp_spec = spec_p.parent / f"{spec_p.name}_tmp_{os.getpid()}"
        if tmp_spec.exists():
            shutil.rmtree(tmp_spec)
        pm = subprocess.run(
            [h2r_bin, "prepare-metrics", f"task={task_p}", f"output={tmp_spec}"],
            cwd=str(bench_p),
            capture_output=True,
            text=True,
        )
        if pm.returncode != 0:
            raise RuntimeError(f"prepare-metrics failed:\nSTDOUT: {pm.stdout}\nSTDERR: {pm.stderr}")
        if spec_p.exists():
            shutil.rmtree(spec_p)
        tmp_spec.rename(spec_p)

    seeds_arg = "[" + ",".join(str(s) for s in eval_seeds) + "]"
    server_cmd = [
        h2r_bin,
        "evaluate-server",
        f"task={task_p}",
        f"spec={spec_p}",
        f"socket={sock_path}",
        f"output={run_dir}",
        f"backend={backend}",
        "mode=sim",
        f"seeds={seeds_arg}",
        f"timeout_s={timeout_s}",
        f"training_seed={int(training_seed)}",
        f"video.enabled={'true' if render_video else 'false'}",
    ]
    if run_dir.exists():
        shutil.rmtree(run_dir)
    if score_dir.exists():
        shutil.rmtree(score_dir)

    server_log = out_p / "server.log"
    with server_log.open("w", encoding="utf-8") as slog:
        proc = subprocess.Popen(server_cmd, cwd=str(bench_p), stdout=slog, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 60.0
            while not os.path.exists(sock_path):
                if proc.poll() is not None:
                    raise RuntimeError(f"evaluate-server exited early; see {server_log}:\n{server_log.read_text()}")
                if time.time() > deadline:
                    raise TimeoutError(f"Timed out waiting for socket {sock_path}")
                time.sleep(0.1)

            ep_results = run_eval_client(
                sock_path,
                task_p,
                ckpt_p,
                aref_p,
                method_name=method_name,
                cpu_threads=cpu_threads,
            )
            rc = proc.wait(timeout=180)
            if rc != 0:
                raise RuntimeError(f"evaluate-server failed (rc={rc}); see {server_log}:\n{server_log.read_text()}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if os.path.exists(sock_path):
                os.unlink(sock_path)

    score_cmd = [
        h2r_bin,
        "score-evaluation",
        "--run",
        str(run_dir),
        "--spec",
        str(spec_p),
        "--output",
        str(score_dir),
    ]
    sc = subprocess.run(score_cmd, cwd=str(bench_p), capture_output=True, text=True)
    if sc.returncode != 0:
        raise RuntimeError(f"score-evaluation failed:\nSTDOUT: {sc.stdout}\nSTDERR: {sc.stderr}")

    summary = _aggregate_seed_scores(score_dir, run_dir)
    out_summary = {
        "episodes": ep_results,
        "spec_dir": str(spec_p),
        "score_dir": str(score_dir),
        "summary": summary,
    }
    with (out_p / "eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    return out_summary
