# LeanRetarget Reproduction (3-Stage Base Pipeline)

Clean 3-stage reproduction of **LeanRetarget** (*Are We Overcomplicating Physics-Based Dexterous Retargeting?*, arXiv:2612.40583v1) on DexRetargetBench (`h2r-io` / `h2r-bench`), using MuJoCo Warp and FlashSAC.

## Pipeline Stages

1. **Stage 1 — Kinematic Retargeting (`phase1`)**: `src/lean_retarget/kinematic/` — PyTorch batched FK + ADMM SQP with collision avoidance and temporal smoothing (`kin_ref.npz`). Also includes baselines (`regrind`, `toporetarget`, `flashchord`).
2. **Stage 2 — Action Retargeting (`phase2`)**: `src/lean_retarget/action/` — Inverse dynamics initialization + box-constrained whole-trajectory iLQR (`action_ref.npz`).
3. **Stage 3 — Interaction Retargeting (`phase3`)**: `src/lean_retarget/interaction/` — Vectorized MuJoCo Warp environment, Triton/Warp kernels, SuperMimic return-based start-frame sampling, and FlashSAC residual RL policy.
4. **Evaluation (`eval`)**: `src/lean_retarget/eval/` — Client/runner for official `h2r-bench` evaluation.

## Configuration

- `configs/default.yaml`: Default 3-stage configuration (Sharpa Wave).
- `configs/wuji_hand2.yaml`: Wuji Hand 2 configuration.
- `configs/ablations/`: Ablation overrides (action ref, hand tracking reward, contact reward, VOC curriculum, kinematic baselines).

## Environment Variables

- `H2R_BENCH_ROOT`: Path to local `h2r-bench` checkout (defaults to `./h2r-bench`).
- `LEAN_RETARGET_RUNS`: Path to run outputs used by tests (defaults to `./runs`).

## Usage

```bash
pip install -e .

lean-retarget phase1 --task /path/to/task --out ./runs/exp/phase1
lean-retarget phase2 --task /path/to/task --kin-ref ./runs/exp/phase1/kin_ref.npz --out ./runs/exp/phase2
lean-retarget phase3 --task /path/to/task --action-ref ./runs/exp/phase2/action_ref.npz --out ./runs/exp/phase3
lean-retarget eval   --task /path/to/task --checkpoint ./runs/exp/phase3/best.pt --action-ref ./runs/exp/phase2/action_ref.npz --out ./runs/exp/eval
```

Or run the full pipeline:

```bash
lean-retarget run-all --task /path/to/task --out ./runs/exp
```

For Wuji Hand 2, pass `--config configs/wuji_hand2.yaml`.

## Scope

This repository contains only the **base single-demonstration 3-stage LeanRetarget reproduction** (no spatial generalization extensions).
