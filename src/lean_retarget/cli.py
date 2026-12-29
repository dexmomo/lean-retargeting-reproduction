"""CLI entry point for LeanRetarget."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml

from lean_retarget.config import load_config
from lean_retarget.task_io import load_task_bundle


def _parse_overrides(raw_overrides: list[str] | None) -> list:
    out = []
    for item in raw_overrides or []:
        if Path(item).exists():
            out.append(item)
        elif "=" in item:
            k, v = item.split("=", 1)
            # Parse scalar, bool, list, dict, null via YAML safe_load
            try:
                val = yaml.safe_load(v)
            except Exception:
                val = v
            keys = k.split(".")
            d: dict = {}
            cur = d
            for kk in keys[:-1]:
                cur[kk] = {}
                cur = cur[kk]
            cur[keys[-1]] = val
            out.append(d)
        else:
            out.append(item)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(prog="lean-retarget", description="LeanRetarget full reproduction CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--task", required=True, help="Path to h2r-task-v2 directory")
        p.add_argument("--out", required=True, help="Output directory")
        p.add_argument("--config", default=None, help="Base YAML config")
        p.add_argument("--override", nargs="*", default=[], help="Override YAML paths or key=val pairs")

    p1 = sub.add_parser("phase1", help="Run Phase 1: Kinematic Retargeting")
    add_common(p1)

    p2 = sub.add_parser("phase2", help="Run Phase 2: Action Retargeting (ID + iLQR)")
    add_common(p2)
    p2.add_argument("--kin-ref", required=True, help="Path to kin_ref.npz")

    p3 = sub.add_parser("phase3", help="Run Phase 3: Interaction Retargeting (FlashSAC)")
    add_common(p3)
    p3.add_argument("--action-ref", required=True, help="Path to action_ref.npz")

    pe = sub.add_parser("eval", help="Evaluate checkpoint with official h2r-bench evaluate-server")
    pe.add_argument("--task", required=True)
    pe.add_argument("--checkpoint", required=True)
    pe.add_argument("--action-ref", required=True)
    pe.add_argument("--out", required=True)
    pe.add_argument("--config", default=None)
    pe.add_argument("--seeds", nargs="*", type=int, default=None)
    pe.add_argument("--backend", default=None)
    pe.add_argument("--method", default="leanretarget")
    pe.add_argument("--cpu-threads", type=int, default=None)
    pe.add_argument("--bench-root", default=os.environ.get("H2R_BENCH_ROOT", "./h2r-bench"))
    pe.add_argument("--spec-dir", default=None)
    pe.add_argument("--training-seed", type=int, default=None)
    pe.add_argument("--render-video", action="store_true")

    pa = sub.add_parser("run-all", help="Run Phases 1 -> 2 -> 3 -> Official Eval")
    add_common(pa)
    pa.add_argument("--skip-eval", action="store_true")
    pa.add_argument("--seeds", nargs="*", type=int, default=None)

    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.cmd == "phase1":
        cfg = load_config(args.config, _parse_overrides(args.override))
        bundle = load_task_bundle(args.task)
        from lean_retarget.kinematic.retargeter import run_phase1
        res = run_phase1(bundle, cfg, out_dir)
        print(json.dumps(res, indent=2))

    elif args.cmd == "phase2":
        cfg = load_config(args.config, _parse_overrides(args.override))
        bundle = load_task_bundle(args.task)
        from lean_retarget.action.retargeter import run_phase2
        res = run_phase2(bundle, args.kin_ref, cfg, out_dir)
        print(json.dumps(res, indent=2))

    elif args.cmd == "phase3":
        cfg = load_config(args.config, _parse_overrides(args.override))
        bundle = load_task_bundle(args.task)
        from lean_retarget.interaction.trainer import run_phase3
        res = run_phase3(bundle, args.action_ref, cfg, out_dir)
        print(json.dumps(res, indent=2))

    elif args.cmd == "eval":
        cfg = load_config(args.config)
        eval_cfg = cfg.get("eval", {})
        seeds = args.seeds if args.seeds is not None else list(eval_cfg.get("seeds", list(range(10))))
        backend = args.backend if args.backend is not None else str(eval_cfg.get("backend", "mujoco"))
        cpu_threads = args.cpu_threads if args.cpu_threads is not None else int(eval_cfg.get("cpu_threads", 2))
        from lean_retarget.eval.runner import run_official_eval
        res = run_official_eval(
            args.task, args.checkpoint, args.action_ref, args.out,
            bench_root=args.bench_root,
            seeds=seeds, backend=backend, method_name=args.method,
            cpu_threads=cpu_threads, spec_dir=args.spec_dir,
            training_seed=args.training_seed, render_video=args.render_video,
        )
        print(json.dumps(res, indent=2))

    elif args.cmd == "run-all":
        cfg = load_config(args.config, _parse_overrides(args.override))
        bundle = load_task_bundle(args.task)
        from lean_retarget.kinematic.retargeter import run_phase1
        from lean_retarget.action.retargeter import run_phase2
        from lean_retarget.interaction.trainer import run_phase3

        p1_dir = out_dir / "phase1"
        p2_dir = out_dir / "phase2"
        p3_dir = out_dir / "phase3"
        print("=== PHASE 1: KINEMATIC RETARGETING ===", flush=True)
        r1 = run_phase1(bundle, cfg, p1_dir)
        print(json.dumps(r1, indent=2), flush=True)

        use_action_ref = bool(cfg["phase3"].get("ablations", {}).get("use_action_ref", True))
        if use_action_ref:
            print("=== PHASE 2: ACTION RETARGETING ===", flush=True)
            r2 = run_phase2(bundle, p1_dir / "kin_ref.npz", cfg, p2_dir)
            print(json.dumps(r2, indent=2), flush=True)
            p3_ref_path = p2_dir / "action_ref.npz"
            p2_stats_path = p2_dir / "action_stats.json"
        else:
            p3_ref_path = p1_dir / "kin_ref.npz"
            p2_stats_path = None

        print("=== PHASE 3: INTERACTION RETARGETING ===", flush=True)
        r3 = run_phase3(
            bundle, p3_ref_path, cfg, p3_dir,
            kin_stats_path=p1_dir / "kin_stats.json",
            action_stats_path=p2_stats_path,
        )
        print(json.dumps({k: v for k, v in r3.items() if k != "val_history"}, indent=2), flush=True)

        if not args.skip_eval:
            print("=== OFFICIAL DEXRETARGETBENCH EVALUATION ===", flush=True)
            from lean_retarget.eval.runner import run_official_eval
            eval_cfg = cfg.get("eval", {})
            seeds = args.seeds if args.seeds is not None else list(eval_cfg.get("seeds", list(range(10))))
            re_ = run_official_eval(
                args.task, p3_dir / "best.pt", p3_ref_path, out_dir / "eval",
                seeds=seeds,
                backend=str(eval_cfg.get("backend", "mujoco")),
                cpu_threads=int(eval_cfg.get("cpu_threads", 2)),
                training_seed=int(cfg.get("seed", 42)),
            )
            print(json.dumps(re_, indent=2), flush=True)


if __name__ == "__main__":
    main()
