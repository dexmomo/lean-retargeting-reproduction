"""Per-task FlashSAC training loop with Issue #33 validation & stopping rule."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lean_retarget.interaction.env import LeanRetargetVecEnv
from lean_retarget.interaction.flash_sac import FlashSACAgent
from lean_retarget.task_io import TaskBundle


def run_phase3(
    bundle: TaskBundle,
    action_ref_path: str | Path,
    cfg: dict,
    out_dir: str | Path,
    kin_stats_path: str | Path | None = None,
    action_stats_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train one residual FlashSAC policy per task on unmodified dynamics (or ablation)."""
    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg_p3 = cfg["phase3"]
    cfg_algo = cfg_p3["algo"]
    cfg_tr = cfg_p3["training"]
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = str(cfg.get("device", "cuda"))
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    env = LeanRetargetVecEnv(
        bundle=bundle,
        action_ref_path=action_ref_path,
        cfg_p3=cfg_p3,
        device=device,
        seed=seed,
    )
    agent = FlashSACAgent(
        actor_obs_dim=env.enc.actor_obs_dim,
        critic_obs_dim=env.enc.critic_obs_dim,
        action_dim=env.enc.action_dim,
        cfg_algo=cfg_algo,
        device=device,
    )

    max_iters = int(cfg_tr.get("max_iterations", 20000))
    val_interval = int(cfg_tr.get("val_interval", 1000))
    val_rollouts = int(cfg_tr.get("val_num_rollouts", 100))
    save_interval = int(cfg_tr.get("save_interval", 1000))
    stop_sr_thr = float(cfg_tr.get("stop_sr_threshold", 99.0))
    stop_auc_margin = float(cfg_tr.get("stop_auc_margin", 1.0))
    stop_consec = int(cfg_tr.get("stop_consecutive", 2))
    log_interval = int(cfg_tr.get("log_interval", 50))
    updates_per_step = int(cfg_algo.get("updates_per_step", 2))
    learning_starts = int(cfg_algo.get("learning_starts", 20))

    a_obs, c_obs = env.reset_all()
    history: list[dict[str, Any]] = []
    best_auc_eligible = -1.0
    best_auc_obj = -1.0
    best_auc_any = -1.0
    best_iter = 0
    best_ckpt_path = out_path / "best.pt"
    best_obj_ckpt_path = out_path / "best_obj.pt"
    consec_stop_hits = 0
    first_100_sr_time: float | None = None
    first_100_sr_iter: int | None = None
    stop_reason = "max_iterations"

    action_ref_p = Path(action_ref_path).resolve()
    h_ar = hashlib.sha256()
    with action_ref_p.open("rb") as f_ar:
        for chunk in iter(lambda: f_ar.read(1024 * 1024), b""):
            h_ar.update(chunk)
    action_ref_sha256 = h_ar.hexdigest()

    def save_ckpt(path: Path, iteration: int, val_metrics: dict[str, Any] | None = None) -> None:
        torch.save(
            {
                "iteration": iteration,
                "agent": agent.state_dict(),
                "sampler": env.sampler.state_dict(),
                "config": cfg,
                "action_ref_sha256": action_ref_sha256,
                "val_metrics": val_metrics or {},
            },
            path,
        )

    t_train_start = time.perf_counter()
    for it in range(1, max_iters + 1):
        need_log = (it % log_interval == 0) or (it == 1)
        env.set_iteration(it)
        z = agent.act_collect(a_obs)

        # Overlap graphed FlashSAC Tensor-Core backprop with MJWarp GPU physics on separate CUDA streams!
        async_upd = (it > learning_starts) and agent.launch_update_batch_async(updates_per_step)
        next_a_obs, next_c_obs, rew, terminated, truncated, info = env.step(z, collect_info=need_log)
        upd_metrics: dict[str, float] = {}
        if async_upd:
            upd_metrics = agent.finish_update_batch_async(need_metrics=need_log)

        dones_any = terminated | truncated
        agent.reset_exploration(dones_any)
        if agent.normalize_reward:
            agent.reward_norm.update(rew, dones_any.float())
        agent.replay.add_batch(
            a_obs, c_obs, z, rew, next_a_obs, next_c_obs, dones_any.float(), truncated.float()
        )
        a_obs, c_obs = info["post_reset_a_obs"], info["post_reset_c_obs"]

        if (it > learning_starts) and (not async_upd):
            upd_metrics = agent.update_batch(updates_per_step, need_metrics=need_log)

        if need_log:
            elapsed = time.perf_counter() - t_train_start
            r_pos_v = info["r_pos"]
            r_sm_v = info["r_smooth"]
            fail_rate_v = info.get("fail_rate", float(terminated.float().mean().item()))
            nacon_v = info.get("nacon", 0)
            nacon_cap = info.get("nacon_cap", 1)
            msg = (
                f"[P3 iter {it:5d}/{max_iters}] {elapsed:6.1f}s "
                f"rew={rew.mean().item():+.4f} pos={r_pos_v:.3f} sm={r_sm_v:+.3f} "
                f"fail={fail_rate_v:.3f} con={nacon_v}/{nacon_cap}"
            )
            if upd_metrics:
                ql = upd_metrics.get("critic_loss", 0.0)
                al = upd_metrics.get("actor_loss", 0.0)
                tp = upd_metrics.get("temp", 0.0)
                sd = upd_metrics.get("policy_std", 0.0)
                za = upd_metrics.get("z_abs", 0.0)
                msg += f" ql={ql:.3f} al={al:.3f} t={tp:.5f} std={sd:.3f} |z|={za:.2f}"
            print(msg, flush=True)

        if it % val_interval == 0 or it == max_iters:
            val = env.evaluate_policy(agent.actor_ema, num_rollouts=val_rollouts)
            elapsed = time.perf_counter() - t_train_start
            val["iteration"] = it
            val["elapsed_s"] = elapsed
            history.append(val)

            sr_obj_max = val["sr_obj_max_pct"]
            sr_obj_mean = val["sr_obj_mean_pct"]
            sr_max = val["sr_max_pct"]
            sr_mean = val["sr_mean_pct"]
            auc10 = val["auc10_all_pct"]
            surf_cm = val["mean_surface_err_cm"]
            all_sr_pass = min(sr_obj_max, sr_obj_mean, sr_max, sr_mean) >= stop_sr_thr - 1e-6
            obj_sr_pass = min(sr_obj_max, sr_obj_mean) >= stop_sr_thr - 1e-6

            b_probs = np.round(env.sampler.get_sampling_probs().cpu().numpy(), 2).tolist()
            b_rets = np.round(env.sampler.bin_return_ema.cpu().numpy(), 3).tolist()
            print(
                f"  >>> VAL iter={it} ({elapsed:.1f}s): "
                f"SR-Obj-Max={sr_obj_max:.1f}% SR-Obj-Mean={sr_obj_mean:.1f}% "
                f"SR-Max={sr_max:.1f}% SR-Mean={sr_mean:.1f}% AUC10={auc10:.2f}% "
                f"obj_err={surf_cm:.2f}cm tip_err={val['mean_tip_err_cm']:.2f}cm\n"
                f"      bins_ret={b_rets} bins_prob={b_probs}",
                flush=True,
            )

            if sr_obj_max >= 100.0 and first_100_sr_time is None:
                first_100_sr_time = elapsed
                first_100_sr_iter = it

            if it % save_interval == 0 or it == max_iters:
                save_ckpt(ckpt_dir / f"iter_{it:06d}.pt", it, val)

            prev_best_eligible = best_auc_eligible
            prev_best_obj = best_auc_obj
            if obj_sr_pass and auc10 >= best_auc_obj:
                best_auc_obj = auc10
                save_ckpt(best_obj_ckpt_path, it, val)

            if all_sr_pass and auc10 >= best_auc_eligible:
                best_auc_eligible = auc10
                best_iter = it
                save_ckpt(best_ckpt_path, it, val)
            elif best_auc_eligible < 0.0 and obj_sr_pass and auc10 >= prev_best_obj:
                best_iter = it
                save_ckpt(best_ckpt_path, it, val)
            elif best_auc_eligible < 0.0 and best_auc_obj < 0.0 and auc10 >= best_auc_any:
                best_auc_any = auc10
                best_iter = it
                save_ckpt(best_ckpt_path, it, val)

            # Issue #33 stopping rule: 2 CONSECUTIVE validations with all 4 SRs >= 99% AND
            # AUC10 <= best_earlier + 1.0 (counter resets to 0 on first pass or > +1.0% jump!)
            if all_sr_pass and prev_best_eligible >= 0.0 and auc10 <= prev_best_eligible + stop_auc_margin:
                consec_stop_hits += 1
                if consec_stop_hits >= stop_consec:
                    stop_reason = f"issue33_stopping_rule_at_iter_{it}"
                    print(f"  >>> STOPPING: {stop_reason}", flush=True)
                    break
            else:
                consec_stop_hits = 0

    total_train_s = time.perf_counter() - t0
    if not best_ckpt_path.exists():
        save_ckpt(best_ckpt_path, max_iters, history[-1] if history else {})

    p1_s = 0.0
    p2_s = 0.0
    if kin_stats_path and Path(kin_stats_path).exists():
        p1_s = float(json.loads(Path(kin_stats_path).read_text()).get("wall_time_s", 0.0))
    if action_stats_path and Path(action_stats_path).exists():
        p2_s = float(json.loads(Path(action_stats_path).read_text()).get("wall_time_s", 0.0))
    total_s = p1_s + p2_s + total_train_s

    build_record = {
        "dataset": bundle.dataset,
        "profile": bundle.profile,
        "duration_s": bundle.duration_s,
        "seed": seed,
        "stop_reason": stop_reason,
        "best_iteration": best_iter,
        "best_checkpoint": str(best_ckpt_path),
        "best_val_auc10_pct": float(
            best_auc_eligible if best_auc_eligible >= 0 else (best_auc_obj if best_auc_obj >= 0 else best_auc_any)
        ),
        "first_100_sr_iter": first_100_sr_iter,
        "first_100_sr_time_s": first_100_sr_time,
        "phase1_time_s": p1_s,
        "phase2_time_s": p2_s,
        "phase3_time_s": total_train_s,
        "total_time_s": total_s,
        "synthesis_time_ratio": float(total_s / max(bundle.duration_s, 1e-6)),
        "val_history": history,
    }
    with (out_path / "build_record.json").open("w", encoding="utf-8") as f:
        json.dump(build_record, f, indent=2)
    return build_record
