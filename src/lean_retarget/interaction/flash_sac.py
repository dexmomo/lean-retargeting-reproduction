"""Faithful PyTorch FlashSAC implementation matching Holiday-Robot/FlashSAC (Kim et al. RSS 2026)
and LeanRetarget Appendix C — turbocharged with Blackwell FP16 Tensor Cores, custom Triton
fused kernels (zero-transpose EnsembleBN+ReLU+Res, RMSNorm, C51 TD-target, in-place UnitNorm),
half-batch head slicing, and full-update-loop CUDA Graphs (including in-graph replay gather!).
"""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from lean_retarget.interaction.triton_kernels import (
    fused_c51_td_target,
    fused_ensemble_bn,
    fused_rms_norm,
    fused_unit_bn,
    unit_norm_bn_inplace,
    unit_norm_rows_inplace,
)

# Static FP16 loss scale (zero CPU-GPU sync, 100% CUDA Graph capturable, eliminates FP16 underflow)
_FP16_LOSS_SCALE = 64.0
_FP16_INV_LOSS_SCALE = 1.0 / _FP16_LOSS_SCALE


def safe_tanh_log_det_jacobian(x: torch.Tensor) -> torch.Tensor:
    return 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))


def _build_truncated_zeta_cdf(mu: float, max_n: int, device: torch.device) -> torch.Tensor:
    ns = torch.arange(1, max(1, int(max_n)) + 1, dtype=torch.float32, device=device)
    pmf = ns ** (-float(mu))
    pmf = pmf / pmf.sum()
    return torch.cumsum(pmf, dim=0)


class UnitLinear(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.w = nn.Linear(input_dim, output_dim, bias=False)
        nn.init.orthogonal_(self.w.weight, gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.w.weight.to(x.dtype) if self.w.weight.dtype != x.dtype else self.w.weight)

    def normalize_parameters(self) -> None:
        unit_norm_rows_inplace(self.w.weight)


class UnitBatchNorm(nn.Module):
    def __init__(self, input_dim: int, momentum: float = 0.01, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(input_dim))
        self.bias = nn.Parameter(torch.zeros(input_dim))
        self.register_buffer("running_mean", torch.zeros(input_dim))
        self.register_buffer("running_var", torch.ones(input_dim))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))
        self._nbt = 0
        self.momentum = momentum
        self.eps = eps

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        nbt_key = prefix + "num_batches_tracked"
        if nbt_key not in state_dict and (prefix + "running_mean") in state_dict:
            state_dict[nbt_key] = torch.tensor(1000, dtype=torch.long)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._nbt = int(self.num_batches_tracked.item())

    def forward(
        self,
        x: torch.Tensor,
        training: bool,
        apply_relu: bool = False,
        residual: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        eff_m = self.momentum
        if training:
            if self._nbt < 200:
                self._nbt += 1
                eff_m = max(self.momentum, 1.0 / self._nbt)
                with torch.no_grad():
                    self.num_batches_tracked.fill_(self._nbt)
            else:
                self._nbt += 1
        return fused_unit_bn(
            x,
            self.weight,
            self.bias,
            self.running_mean,
            self.running_var,
            residual=residual,
            training=training,
            momentum=eff_m,
            eps=self.eps,
            apply_relu=apply_relu,
            out_dtype=out_dtype,
        )

    def normalize_parameters(self) -> None:
        unit_norm_bn_inplace(self.weight, self.bias)


class UnitRMSNorm(nn.Module):
    def __init__(self, input_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(input_dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_rms_norm(x, self.weight, self.eps)

    def normalize_parameters(self) -> None:
        unit_norm_bn_inplace(self.weight, None)


class FlashSACEmbedder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.norm = UnitBatchNorm(input_dim)
        self.w = UnitLinear(input_dim, hidden_dim)

    def forward(self, x: torch.Tensor, training: bool, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        return self.w(self.norm(x, training=training, out_dtype=out_dtype))


class FlashSACBlock(nn.Module):
    def __init__(self, hidden_dim: int, expansion: int = 4) -> None:
        super().__init__()
        self.w1 = UnitLinear(hidden_dim, hidden_dim * expansion)
        self.norm1 = UnitBatchNorm(hidden_dim * expansion)
        self.w2 = UnitLinear(hidden_dim * expansion, hidden_dim)
        self.norm2 = UnitBatchNorm(hidden_dim)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        h = self.norm1(self.w1(x), training=training, apply_relu=True)
        return self.norm2(self.w2(h), training=training, apply_relu=True, residual=x)


class NormalTanhPolicy(nn.Module):
    """Gaussian+tanh residual head with exact zero-mean & small-std init for every state (Appendix C-A)."""

    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        init_std: float = 0.08,
        log_std_min: float = -5.0,
        log_std_max: float = -0.5,
        mean_bound: float = 2.5,
    ) -> None:
        super().__init__()
        self.in_scale = 1.0 / math.sqrt(float(hidden_dim))
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        self.mean_bound = float(mean_bound)

        self.std_head = nn.Linear(hidden_dim, action_dim)
        nn.init.zeros_(self.std_head.weight)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        target_log_std = math.log(max(float(init_std), 1e-4))
        frac = (target_log_std - self.log_std_min) / max(self.log_std_max - self.log_std_min, 1e-6)
        u = min(max(2.0 * frac - 1.0, -0.995), 0.995)
        raw_bias = 0.5 * math.log((1.0 + u) / (1.0 - u))  # atanh(u)
        nn.init.constant_(self.std_head.bias, raw_bias)

    def get_mean_and_std(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xh = x.float() * self.in_scale
        raw_mean = self.mean_head(xh)
        mean = self.mean_bound * torch.tanh(raw_mean / self.mean_bound)
        raw_log_std = self.std_head(xh)
        log_std = self.log_std_min + (self.log_std_max - self.log_std_min) * 0.5 * (1.0 + torch.tanh(raw_log_std))
        std = torch.exp(log_std)
        return mean, std

    def forward(self, x: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mean, std = self.get_mean_and_std(x)
        if deterministic:
            return torch.tanh(mean), {"mean": mean, "std": std}
        eps = torch.randn_like(mean)
        raw_action = mean + std * eps
        tanh_action = torch.tanh(raw_action)
        log_prob = -0.5 * (eps * eps + 2.0 * torch.log(std.clamp_min(1e-8)) + math.log(2.0 * math.pi))
        log_prob = (log_prob - safe_tanh_log_det_jacobian(raw_action)).sum(dim=-1)
        return tanh_action, {"log_prob": log_prob, "mean": mean, "std": std}


class FlashSACActor(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        init_std: float = 0.08,
        log_std_min: float = -5.0,
        log_std_max: float = -0.5,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.embedder = FlashSACEmbedder(obs_dim, hidden_dim)
        self.encoder = nn.ModuleList([FlashSACBlock(hidden_dim) for _ in range(num_blocks)])
        self.post_norm = UnitRMSNorm(hidden_dim)
        self.predictor = NormalTanhPolicy(
            hidden_dim, action_dim, init_std=init_std, log_std_min=log_std_min, log_std_max=log_std_max
        )
        self.normalize_parameters()

    def normalize_parameters(self) -> None:
        for m in self.modules():
            if m is not self and hasattr(m, "normalize_parameters"):
                m.normalize_parameters()

    def encode(
        self,
        obs: torch.Tensor,
        training: bool,
        slice_first_half: bool = False,
        compute_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        x = self.embedder(obs, training=training, out_dtype=compute_dtype)
        for blk in self.encoder:
            x = blk(x, training=training)
        if slice_first_half:
            x = x[: x.shape[0] // 2]
        return self.post_norm(x)

    def get_mean_and_std(
        self, obs: torch.Tensor, training: bool = False, compute_dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.predictor.get_mean_and_std(self.encode(obs, training=training, compute_dtype=compute_dtype))

    def forward(
        self,
        obs: torch.Tensor,
        training: bool = False,
        deterministic: bool = False,
        slice_first_half: bool = False,
        compute_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h = self.encode(obs, training=training, slice_first_half=slice_first_half, compute_dtype=compute_dtype)
        return self.predictor(h, deterministic=deterministic)

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        action, _ = self.forward(obs, training=False, deterministic=True)
        return action


class EnsembleUnitLinear(nn.Module):
    def __init__(self, num_ensemble: int, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_ensemble, out_dim, in_dim))
        for i in range(num_ensemble):
            nn.init.orthogonal_(self.weight[i], gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(x.dtype) if self.weight.dtype != x.dtype else self.weight
        return torch.bmm(x, w.transpose(1, 2))

    def normalize_parameters(self) -> None:
        unit_norm_rows_inplace(self.weight)


class EnsembleUnitBatchNorm(nn.Module):
    def __init__(self, num_ensemble: int, dim: int, momentum: float = 0.01, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_ensemble, dim))
        self.bias = nn.Parameter(torch.zeros(num_ensemble, dim))
        self.register_buffer("running_mean", torch.zeros(num_ensemble, dim))
        self.register_buffer("running_var", torch.ones(num_ensemble, dim))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))
        self._nbt = 0
        self.momentum = momentum
        self.eps = eps

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        nbt_key = prefix + "num_batches_tracked"
        if nbt_key not in state_dict and (prefix + "running_mean") in state_dict:
            state_dict[nbt_key] = torch.tensor(1000, dtype=torch.long)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._nbt = int(self.num_batches_tracked.item())

    def forward(
        self,
        x: torch.Tensor,
        training: bool,
        apply_relu: bool = False,
        residual: torch.Tensor | None = None,
        update_running_stats: bool = True,
        out_dtype: torch.dtype | None = None,
        expand_in: bool = False,
    ) -> torch.Tensor:
        eff_m = self.momentum
        if training and update_running_stats:
            if self._nbt < 200:
                self._nbt += 1
                eff_m = max(self.momentum, 1.0 / self._nbt)
                with torch.no_grad():
                    self.num_batches_tracked.fill_(self._nbt)
            else:
                self._nbt += 1
        return fused_ensemble_bn(
            x,
            self.weight,
            self.bias,
            self.running_mean,
            self.running_var,
            residual=residual,
            training=training,
            momentum=eff_m,
            eps=self.eps,
            apply_relu=apply_relu,
            update_running_stats=update_running_stats,
            out_dtype=out_dtype,
            expand_in=expand_in,
        )

    def normalize_parameters(self) -> None:
        unit_norm_bn_inplace(self.weight, self.bias)


class EnsembleUnitRMSNorm(nn.Module):
    def __init__(self, num_ensemble: int, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_ensemble, dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_rms_norm(x, self.weight, self.eps)

    def normalize_parameters(self) -> None:
        unit_norm_bn_inplace(self.weight, None)


class EnsembleBlock(nn.Module):
    def __init__(self, num_ensemble: int, hidden_dim: int, expansion: int = 4) -> None:
        super().__init__()
        self.w1 = EnsembleUnitLinear(num_ensemble, hidden_dim, hidden_dim * expansion)
        self.norm1 = EnsembleUnitBatchNorm(num_ensemble, hidden_dim * expansion)
        self.w2 = EnsembleUnitLinear(num_ensemble, hidden_dim * expansion, hidden_dim)
        self.norm2 = EnsembleUnitBatchNorm(num_ensemble, hidden_dim)

    def forward(self, x: torch.Tensor, training: bool, update_running_stats: bool = True) -> torch.Tensor:
        h = self.norm1(self.w1(x), training=training, apply_relu=True, update_running_stats=update_running_stats)
        return self.norm2(
            self.w2(h), training=training, apply_relu=True, residual=x, update_running_stats=update_running_stats
        )


class FlashSACDoubleCritic(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        num_blocks: int = 2,
        num_atoms: int = 101,
        min_v: float = -5.0,
        max_v: float = 5.0,
        num_qs: int = 2,
    ) -> None:
        super().__init__()
        self.num_qs = int(num_qs)
        self.num_atoms = int(num_atoms)
        self.in_norm = EnsembleUnitBatchNorm(num_qs, input_dim)
        self.in_w = EnsembleUnitLinear(num_qs, input_dim, hidden_dim)
        self.encoder = nn.ModuleList([EnsembleBlock(num_qs, hidden_dim) for _ in range(num_blocks)])
        self.post_norm = EnsembleUnitRMSNorm(num_qs, hidden_dim)
        self.logit_w = EnsembleUnitLinear(num_qs, hidden_dim, num_atoms)
        self.logit_bias = nn.Parameter(torch.zeros(num_qs, num_atoms))
        self.register_buffer("support", torch.linspace(min_v, max_v, num_atoms))
        self.normalize_parameters()

    def normalize_parameters(self) -> None:
        for m in self.modules():
            if m is not self and hasattr(m, "normalize_parameters"):
                m.normalize_parameters()

    def forward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        training: bool,
        slice_mode: str | None = None,
        need_values: bool = True,
        need_log_probs: bool = True,
        update_running_stats: bool = True,
        compute_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        x = torch.cat([obs, actions], dim=-1)
        x = self.in_w(
            self.in_norm(
                x,
                training=training,
                update_running_stats=update_running_stats,
                out_dtype=compute_dtype,
                expand_in=True,
            )
        )
        for blk in self.encoder:
            x = blk(x, training=training, update_running_stats=update_running_stats)
        if slice_mode == "first":
            x = x[:, : x.shape[1] // 2]
        elif slice_mode == "second":
            x = x[:, x.shape[1] // 2 :]
        x = self.post_norm(x)
        logits = self.logit_w(x).float() + self.logit_bias.unsqueeze(1)
        if need_log_probs:
            log_probs = F.log_softmax(logits, dim=-1)
            values = torch.matmul(log_probs.exp(), self.support) if need_values else None
            return values, log_probs
        probs = F.softmax(logits, dim=-1)
        values = torch.matmul(probs, self.support)
        return values, None


class RunningMeanStd:
    def __init__(self, device: torch.device) -> None:
        self.mean = torch.zeros(1, device=device, dtype=torch.float32)
        self.var = torch.ones(1, device=device, dtype=torch.float32)
        self.count = torch.tensor(1e-4, device=device, dtype=torch.float32)

    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1).float()
        if x.numel() == 0:
            return
        bm = x.mean()
        bv = x.var(unbiased=False)
        bc = float(x.numel())
        delta = bm - self.mean
        tc = self.count + bc
        self.mean.copy_(self.mean + delta * (bc / tc))
        self.var.copy_((self.var * self.count + bv * bc + delta * delta * self.count * bc / tc) / tc)
        self.count.copy_(tc)


class RewardNormalizer:
    """Running discounted-return normalizer with proper post-step episode reset."""

    def __init__(self, gamma: float, g_max: float, device: torch.device, eps: float = 1e-8) -> None:
        self.gamma = float(gamma)
        self.g_max = float(g_max)
        self.eps = float(eps)
        self.device = device
        self.rms = RunningMeanStd(device)
        self.g_r = torch.zeros(0, device=device, dtype=torch.float32)
        self.g_r_max = torch.tensor(0.0, device=device, dtype=torch.float32)

    def update(self, rewards: torch.Tensor, dones: torch.Tensor) -> None:
        r = rewards.float()
        d = dones.float().clamp(0.0, 1.0)
        if self.g_r.shape != r.shape:
            self.g_r = torch.zeros_like(r)
        self.g_r.mul_(self.gamma).add_(r)
        self.g_r_max.copy_(torch.maximum(self.g_r_max, self.g_r.abs().max()))
        self.rms.update(self.g_r)
        self.g_r.mul_(1.0 - d)

    def normalize(self, rewards: torch.Tensor) -> torch.Tensor:
        denom = torch.maximum(torch.sqrt(self.rms.var + self.eps), self.g_r_max / max(self.g_max, self.eps))
        return rewards / denom.clamp_min(1e-6)


class GPUReplayBuffer:
    """Fast circular GPU replay buffer (zero-sync GPU size tensor for in-graph sampling)."""

    def __init__(
        self,
        capacity: int,
        actor_obs_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        device: torch.device,
        storage_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.capacity = int(capacity)
        self.device = device
        self.ptr = 0
        self.size = 0
        self.size_f = torch.zeros(1, dtype=torch.float32, device=device)
        self.actor_obs = torch.empty((capacity, actor_obs_dim), dtype=storage_dtype, device=device)
        self.next_actor_obs = torch.empty((capacity, actor_obs_dim), dtype=storage_dtype, device=device)
        self.critic_obs = torch.empty((capacity, critic_obs_dim), dtype=storage_dtype, device=device)
        self.next_critic_obs = torch.empty((capacity, critic_obs_dim), dtype=storage_dtype, device=device)
        self.actions = torch.empty((capacity, action_dim), dtype=storage_dtype, device=device)
        self.rewards = torch.empty((capacity,), dtype=torch.float32, device=device)
        self.dones = torch.empty((capacity,), dtype=torch.float32, device=device)
        self.truncated = torch.empty((capacity,), dtype=torch.float32, device=device)

    def add_batch(
        self,
        a_obs: torch.Tensor,
        c_obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        next_a_obs: torch.Tensor,
        next_c_obs: torch.Tensor,
        done: torch.Tensor,
        truncated: torch.Tensor,
    ) -> None:
        n = a_obs.shape[0]
        if n >= self.capacity:
            a_obs = a_obs[-self.capacity :]
            c_obs = c_obs[-self.capacity :]
            act = act[-self.capacity :]
            rew = rew[-self.capacity :]
            next_a_obs = next_a_obs[-self.capacity :]
            next_c_obs = next_c_obs[-self.capacity :]
            done = done[-self.capacity :]
            truncated = truncated[-self.capacity :]
            n = self.capacity
        end = self.ptr + n
        if end <= self.capacity:
            sl = slice(self.ptr, end)
            self.actor_obs[sl] = a_obs
            self.critic_obs[sl] = c_obs
            self.actions[sl] = act
            self.rewards[sl] = rew
            self.next_actor_obs[sl] = next_a_obs
            self.next_critic_obs[sl] = next_c_obs
            self.dones[sl] = done
            self.truncated[sl] = truncated
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.actor_obs[self.ptr :] = a_obs[:first]
            self.actor_obs[:rem] = a_obs[first:]
            self.critic_obs[self.ptr :] = c_obs[:first]
            self.critic_obs[:rem] = c_obs[first:]
            self.actions[self.ptr :] = act[:first]
            self.actions[:rem] = act[first:]
            self.rewards[self.ptr :] = rew[:first]
            self.rewards[:rem] = rew[first:]
            self.next_actor_obs[self.ptr :] = next_a_obs[:first]
            self.next_actor_obs[:rem] = next_a_obs[first:]
            self.next_critic_obs[self.ptr :] = next_c_obs[:first]
            self.next_critic_obs[:rem] = next_c_obs[first:]
            self.dones[self.ptr :] = done[:first]
            self.dones[:rem] = done[first:]
            self.truncated[self.ptr :] = truncated[:first]
            self.truncated[:rem] = truncated[first:]
        self.ptr = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return {
            "a_obs": self.actor_obs[idx].float(),
            "c_obs": self.critic_obs[idx].float(),
            "act": self.actions[idx].float(),
            "rew": self.rewards[idx],
            "next_a_obs": self.next_actor_obs[idx].float(),
            "next_c_obs": self.next_critic_obs[idx].float(),
            "done": self.dones[idx],
            "truncated": self.truncated[idx],
        }


def compute_categorical_td_target(
    support: torch.Tensor,
    target_log_probs: torch.Tensor,
    reward: torch.Tensor,
    dones: torch.Tensor,
    truncated: torch.Tensor,
    actor_entropy: torch.Tensor,
    gamma: float,
    v_min: float | None = None,
    v_max: float | None = None,
) -> torch.Tensor:
    vmin = float(support[0].item()) if v_min is None else float(v_min)
    vmax = float(support[-1].item()) if v_max is None else float(v_max)
    return fused_c51_td_target(support, target_log_probs, reward, dones, truncated, actor_entropy, gamma, vmin, vmax)


class FlashSACAgent:
    """Complete official-architecture FlashSAC learner turbocharged for Blackwell RTX 5090."""

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        cfg_algo: dict,
        device: str | torch.device = "cuda",
    ) -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda":
            try:
                torch.backends.cuda.matmul.fp32_precision = "tf32"
                torch.backends.cudnn.conv.fp32_precision = "tf32"
            except Exception:
                pass
        self.cfg = cfg_algo
        self.actor_obs_dim = int(actor_obs_dim)
        self.critic_obs_dim = int(critic_obs_dim)
        self.action_dim = int(action_dim)
        self.gamma = float(cfg_algo.get("gamma", 0.97))
        self.tau = float(cfg_algo.get("tau", 0.01))
        self.actor_ema_decay = float(cfg_algo.get("actor_ema_decay", 0.995))
        self.policy_frequency = int(cfg_algo.get("policy_frequency", 2))
        self.batch_size = int(cfg_algo.get("batch_size", 2048))
        self.use_amp = bool(cfg_algo.get("use_amp", True)) and self.device.type == "cuda"
        # Blackwell sm_120 FP16 Tensor Cores are ~1.82x faster than BF16 bmm and 16x more accurate!
        self.amp_dtype = torch.float16 if self.use_amp else torch.float32
        self.critic_min_v = float(cfg_algo.get("critic_min_v", -5.0))
        self.critic_max_v = float(cfg_algo.get("critic_max_v", 5.0))

        self.actor = FlashSACActor(
            actor_obs_dim,
            action_dim,
            hidden_dim=int(cfg_algo.get("actor_hidden_dim", 256)),
            num_blocks=int(cfg_algo.get("actor_num_blocks", 2)),
            init_std=float(cfg_algo.get("init_policy_std", 0.08)),
            log_std_min=float(cfg_algo.get("log_std_min", -5.0)),
            log_std_max=float(cfg_algo.get("log_std_max", -0.5)),
        ).to(self.device)
        self.actor_ema = copy.deepcopy(self.actor).to(self.device)
        self.actor_ema.eval()
        for p in self.actor_ema.parameters():
            p.requires_grad_(False)

        self.critic = FlashSACDoubleCritic(
            critic_obs_dim + action_dim,
            hidden_dim=int(cfg_algo.get("critic_hidden_dim", 512)),
            num_blocks=int(cfg_algo.get("critic_num_blocks", 2)),
            num_atoms=int(cfg_algo.get("num_atoms", 101)),
            min_v=self.critic_min_v,
            max_v=self.critic_max_v,
        ).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        self.target_critic.eval()
        for p in self.target_critic.parameters():
            p.requires_grad_(False)

        temp_init = float(cfg_algo.get("temp_initial_value", 0.005))
        self.log_temp = nn.Parameter(torch.tensor([math.log(temp_init)], dtype=torch.float32, device=self.device))
        sigma = max(float(cfg_algo.get("temp_target_sigma", 0.12)), 1e-6)
        self.target_entropy = float(action_dim) * 0.5 * math.log(2.0 * math.pi * math.e * sigma * sigma)

        self._use_cuda_graph = self.device.type == "cuda"
        if self._use_cuda_graph:
            self._actor_lr_t = torch.tensor(float(cfg_algo.get("actor_lr", 3e-4)), device=self.device)
            self._critic_lr_t = torch.tensor(float(cfg_algo.get("critic_lr", 3e-4)), device=self.device)
            self._temp_lr_t = torch.tensor(float(cfg_algo.get("temp_lr", 3e-4)), device=self.device)
            self.actor_opt = torch.optim.Adam(
                self.actor.parameters(), lr=self._actor_lr_t, capturable=True, fused=True
            )
            self.critic_opt = torch.optim.Adam(
                self.critic.parameters(), lr=self._critic_lr_t, capturable=True, fused=True
            )
            self.temp_opt = torch.optim.Adam(
                [self.log_temp], lr=self._temp_lr_t, capturable=True, fused=True
            )
        else:
            self._actor_lr_t = None
            self._critic_lr_t = None
            self._temp_lr_t = None
            self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(cfg_algo.get("actor_lr", 3e-4)))
            self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=float(cfg_algo.get("critic_lr", 3e-4)))
            self.temp_opt = torch.optim.Adam([self.log_temp], lr=float(cfg_algo.get("temp_lr", 3e-4)))

        self._actor_params = list(self.actor.parameters())
        self._actor_ema_params = list(self.actor_ema.parameters())
        self._actor_bufs = list(self.actor.buffers())
        self._actor_ema_bufs = list(self.actor_ema.buffers())
        self._critic_params = list(self.critic.parameters())
        self._target_critic_params = list(self.target_critic.parameters())
        self._critic_bufs = list(self.critic.buffers())
        self._target_critic_bufs = list(self.target_critic.buffers())
        self._bn_modules = [
            m
            for net in (self.actor, self.actor_ema, self.critic, self.target_critic)
            for m in net.modules()
            if hasattr(m, "_nbt")
        ]

        self.normalize_reward = bool(cfg_algo.get("normalize_reward", True))
        self.reward_norm = RewardNormalizer(
            self.gamma, float(cfg_algo.get("normalized_g_max", 5.0)), self.device
        )

        self.replay = GPUReplayBuffer(
            capacity=int(cfg_algo.get("replay_capacity", 1_000_000)),
            actor_obs_dim=actor_obs_dim,
            critic_obs_dim=critic_obs_dim,
            action_dim=action_dim,
            device=self.device,
            storage_dtype=torch.float32,
        )

        # Truncated Zeta temporally-correlated exploration noise (Holiday-Robot/FlashSAC)
        self.zeta_mu = float(cfg_algo.get("noise_zeta_mu", 2.0))
        self.zeta_max = int(cfg_algo.get("noise_zeta_max", 16))
        self.zeta_cdf = _build_truncated_zeta_cdf(self.zeta_mu, self.zeta_max, self.device)
        self._cached_noise: torch.Tensor | None = None
        self._noise_count: torch.Tensor | None = None
        self._noise_n: torch.Tensor | None = None
        self.update_count = 0

        # Lazy CUDA Graph state for update_batch (captures sampling + all N updates in 1 graph!)
        self._upd_graph: torch.cuda.CUDAGraph | None = None
        self._upd_graph_n: int = 0
        self._upd_stream: torch.cuda.Stream | None = None
        self._g_metrics: dict[str, torch.Tensor] = {}

        # Lazy CUDA Graph state for act_collect (FP16 Tensor Core + Zeta exploration in 1 graph!)
        self._act_graph: torch.cuda.CUDAGraph | None = None
        self._act_graph_b: int = 0
        self._g_act_obs: torch.Tensor | None = None
        self._g_act_out: torch.Tensor | None = None

    def _update_lr(self) -> None:
        base_lr = float(self.cfg.get("actor_lr", 3e-4))
        end_lr = float(self.cfg.get("learning_rate_end", 1e-4))
        warmup = max(0, int(self.cfg.get("learning_rate_warmup_steps", 200)))
        decay = max(warmup + 1, int(self.cfg.get("learning_rate_decay_steps", 60000)))
        step = self.update_count
        if warmup > 0 and step < warmup:
            mult = 0.1 + 0.9 * (step / warmup)
        else:
            p = min(max((step - warmup) / (decay - warmup), 0.0), 1.0)
            mult = (end_lr + 0.5 * (base_lr - end_lr) * (1.0 + math.cos(math.pi * p))) / max(base_lr, 1e-12)
        c_peak = float(self.cfg.get("critic_lr", 3e-4))
        if self._actor_lr_t is not None and self._critic_lr_t is not None:
            self._actor_lr_t.fill_(base_lr * mult)
            self._critic_lr_t.fill_(c_peak * mult)
        else:
            for opt, peak in ((self.actor_opt, base_lr), (self.critic_opt, c_peak)):
                for g in opt.param_groups:
                    g["lr"] = peak * mult

    @torch.no_grad()
    def reset_exploration(self, done_mask: torch.Tensor | None = None) -> None:
        if self._noise_count is None:
            return
        if done_mask is None:
            self._noise_count.zero_()
        else:
            self._noise_count.masked_fill_(done_mask.bool(), 0)

    @torch.no_grad()
    def act_collect(self, actor_obs: torch.Tensor) -> torch.Tensor:
        cdtype = self.amp_dtype if self.use_amp else None
        B = actor_obs.shape[0]
        if self.device.type == "cuda" and actor_obs.is_cuda and B >= 16 and self.zeta_max > 1:
            if self._act_graph is None or self._act_graph_b != B:
                if self._cached_noise is None or self._cached_noise.shape != (B, self.action_dim):
                    self._cached_noise = torch.randn((B, self.action_dim), dtype=torch.float32, device=self.device)
                    self._noise_count = torch.zeros(B, dtype=torch.int32, device=self.device)
                    self._noise_n = torch.ones(B, dtype=torch.int32, device=self.device)
                self._g_act_obs = torch.empty_like(actor_obs)
                self._g_act_out = torch.empty((B, self.action_dim), dtype=torch.float32, device=self.device)
                self._g_act_obs.copy_(actor_obs)

                def _act_ops() -> None:
                    mean, std = self.actor.get_mean_and_std(self._g_act_obs, training=False, compute_dtype=cdtype)
                    reinit = (self._noise_count == 0) | (self._noise_count >= self._noise_n)
                    new_eps = torch.randn_like(mean)
                    u = torch.rand((B, 1), device=self.device)
                    new_n = (u < self.zeta_cdf.unsqueeze(0)).to(torch.int32).argmax(dim=-1) + 1
                    self._cached_noise.copy_(torch.where(reinit.unsqueeze(-1), new_eps, self._cached_noise))
                    self._noise_n.copy_(torch.where(reinit, new_n, self._noise_n))
                    self._noise_count.copy_(
                        torch.where(reinit, torch.ones_like(self._noise_count), self._noise_count + 1)
                    )
                    self._g_act_out.copy_(torch.tanh(mean + std * self._cached_noise))

                snap_cn = self._cached_noise.clone()
                snap_nc = self._noise_count.clone()
                snap_nn = self._noise_n.clone()
                s_cap = torch.cuda.Stream(device=self.device)
                s_cap.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(s_cap):
                    _act_ops()
                s_cap.synchronize()
                self._cached_noise.copy_(snap_cn)
                self._noise_count.copy_(snap_nc)
                self._noise_n.copy_(snap_nn)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s_cap):
                    _act_ops()
                s_cap.synchronize()
                self._cached_noise.copy_(snap_cn)
                self._noise_count.copy_(snap_nc)
                self._noise_n.copy_(snap_nn)
                self._act_graph = g
                self._act_graph_b = B

            self._g_act_obs.copy_(actor_obs)
            self._act_graph.replay()
            return self._g_act_out.clone()

        mean, std = self.actor.get_mean_and_std(actor_obs, training=False, compute_dtype=cdtype)
        if self.zeta_max <= 1:
            return torch.tanh(mean + std * torch.randn_like(mean))
        if self._cached_noise is None or self._cached_noise.shape != mean.shape:
            self._cached_noise = torch.randn_like(mean)
            self._noise_count = torch.zeros(B, dtype=torch.int32, device=self.device)
            self._noise_n = torch.ones(B, dtype=torch.int32, device=self.device)
        reinit = (self._noise_count == 0) | (self._noise_count >= self._noise_n)
        new_eps = torch.randn_like(mean)
        u = torch.rand((B, 1), device=self.device)
        new_n = (u < self.zeta_cdf.unsqueeze(0)).to(torch.int32).argmax(dim=-1) + 1
        self._cached_noise.copy_(torch.where(reinit.unsqueeze(-1), new_eps, self._cached_noise))
        self._noise_n.copy_(torch.where(reinit, new_n, self._noise_n))
        self._noise_count.copy_(torch.where(reinit, torch.ones_like(self._noise_count), self._noise_count + 1))
        return torch.tanh(mean + std * self._cached_noise)

    @torch.no_grad()
    def act_eval(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return self.actor_ema.act_deterministic(actor_obs)

    @torch.no_grad()
    def update_ema(self) -> None:
        d = self.actor_ema_decay
        torch._foreach_mul_(self._actor_ema_params, d)
        torch._foreach_add_(self._actor_ema_params, self._actor_params, alpha=1.0 - d)
        self.actor_ema.normalize_parameters()
        torch._foreach_copy_(self._actor_ema_bufs, self._actor_bufs)

    def _unscale_and_clip_grads(self, params: list[nn.Parameter], inv_scale: float, max_norm: float = 10.0) -> None:
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return
        if inv_scale != 1.0:
            torch._foreach_mul_(grads, inv_scale)
        torch.nn.utils.clip_grad_norm_(params, max_norm)

    def _single_update_ops(
        self,
        a_obs: torch.Tensor,
        c_obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        next_a_obs: torch.Tensor,
        next_c_obs: torch.Tensor,
        done: torch.Tensor,
        truncated: torch.Tensor,
        do_actor: bool,
        set_to_none: bool = True,
    ) -> dict[str, torch.Tensor]:
        if self.normalize_reward:
            rew = self.reward_norm.normalize(rew)

        cdtype = self.amp_dtype if self.use_amp else None
        lscale = _FP16_LOSS_SCALE if (self.use_amp and self.amp_dtype == torch.float16) else 1.0
        inv_lscale = _FP16_INV_LOSS_SCALE if lscale != 1.0 else 1.0
        out: dict[str, torch.Tensor] = {}

        # ---- 1. Actor & Temperature update (official FlashSAC joint BatchNorm + half-batch head) ----
        if do_actor:
            self.actor_opt.zero_grad(set_to_none=set_to_none)
            for p in self._critic_params:
                p.requires_grad_(False)
            a_obs_all = torch.cat([a_obs, next_a_obs], dim=0)
            pi_act, pi_info = self.actor(
                a_obs_all, training=True, deterministic=False, slice_first_half=True, compute_dtype=cdtype
            )
            pi_lp = pi_info["log_prob"].float()
            q_vals, _ = self.critic(
                c_obs,
                pi_act,
                training=False,
                need_values=True,
                need_log_probs=False,
                update_running_stats=False,
                compute_dtype=cdtype,
            )
            assert q_vals is not None
            q_min = q_vals.float().min(dim=0).values
            temp = torch.exp(self.log_temp).detach().float()
            actor_loss = (temp * pi_lp - q_min).mean()
            (actor_loss * lscale).backward()
            self._unscale_and_clip_grads(self._actor_params, inv_lscale, 10.0)
            self.actor_opt.step()
            self.actor.normalize_parameters()
            for p in self._critic_params:
                p.requires_grad_(True)

            # Temperature update
            self.temp_opt.zero_grad(set_to_none=set_to_none)
            entropy = -pi_lp.detach()
            temp_loss = (self.log_temp.exp() * (entropy - self.target_entropy)).mean()
            temp_loss.backward()
            self.temp_opt.step()
            with torch.no_grad():
                self.log_temp.clamp_(math.log(1e-5), math.log(0.2))

            self.update_ema()
            out["actor_loss"] = actor_loss.detach()
            out["temp"] = self.log_temp.detach().exp().squeeze()
            out["entropy"] = entropy.mean()
            out["q_mean"] = q_min.detach().mean()
            out["policy_std"] = pi_info["std"].detach().mean()
            out["z_abs"] = torch.tanh(pi_info["mean"].detach()).abs().mean()

        # ---- 2. Critic update (CrossQ joint BN + half-batch head + Triton C51) ----
        with torch.no_grad():
            next_act, next_info = self.actor(
                next_a_obs, training=False, deterministic=False, compute_dtype=cdtype
            )
            next_log_prob = next_info["log_prob"].float()
            obs_all = torch.cat([c_obs, next_c_obs], dim=0)
            act_all = torch.cat([act, next_act], dim=0)
            next_q_vals, next_q_lp = self.target_critic(
                obs_all,
                act_all,
                training=True,
                slice_mode="second",
                need_values=True,
                need_log_probs=True,
                update_running_stats=False,
                compute_dtype=cdtype,
            )
            assert next_q_vals is not None and next_q_lp is not None
            min_idx = next_q_vals.argmin(dim=0)
            gather_idx = min_idx[None, :, None].expand(1, -1, next_q_lp.shape[-1])
            target_lp = torch.gather(next_q_lp, dim=0, index=gather_idx)[0]
            temp = torch.exp(self.log_temp).detach().float()
            target_probs = compute_categorical_td_target(
                self.target_critic.support.float(),
                target_lp,
                rew,
                done,
                truncated,
                temp * next_log_prob,
                self.gamma,
                v_min=self.critic_min_v,
                v_max=self.critic_max_v,
            )

        self.critic_opt.zero_grad(set_to_none=set_to_none)
        _, q_lp = self.critic(
            obs_all,
            act_all,
            training=True,
            slice_mode="first",
            need_values=False,
            need_log_probs=True,
            update_running_stats=True,
            compute_dtype=cdtype,
        )
        assert q_lp is not None
        critic_loss = -(target_probs.unsqueeze(0) * q_lp.float()).sum(dim=-1).mean()
        (critic_loss * lscale).backward()
        self._unscale_and_clip_grads(self._critic_params, inv_lscale, 10.0)
        self.critic_opt.step()
        self.critic.normalize_parameters()

        with torch.no_grad():
            torch._foreach_mul_(self._target_critic_params, 1.0 - self.tau)
            torch._foreach_add_(self._target_critic_params, self._critic_params, alpha=self.tau)
            self.target_critic.normalize_parameters()
            torch._foreach_copy_(self._target_critic_bufs, self._critic_bufs)

        out["critic_loss"] = critic_loss.detach()
        return out

    def update(self, need_metrics: bool = True) -> dict[str, float]:
        if self.replay.size < self.batch_size:
            return {}
        self.update_count += 1
        self._update_lr()
        batch = self.replay.sample(self.batch_size)
        do_actor = (self.update_count % self.policy_frequency) == 0
        out = self._single_update_ops(
            batch["a_obs"],
            batch["c_obs"],
            batch["act"],
            batch["rew"],
            batch["next_a_obs"],
            batch["next_c_obs"],
            batch["done"],
            batch["truncated"],
            do_actor=do_actor,
            set_to_none=True,
        )
        if not need_metrics:
            return {}
        return {k: float(v.item()) for k, v in out.items()}

    def _capture_update_graph(self, num_updates: int) -> None:
        B = self.batch_size
        self._g_metrics = {
            k: torch.zeros(1, dtype=torch.float32, device=self.device)
            for k in ("critic_loss", "actor_loss", "temp", "entropy", "q_mean", "policy_std", "z_abs")
        }
        self.replay.size_f.fill_(float(self.replay.size))
        cap_max = self.replay.capacity - 1

        def _body() -> None:
            # In-graph uniform sampling directly from GPU replay buffer (zero host launch gap!)
            idx_all = (torch.rand((num_updates, B), device=self.device) * self.replay.size_f).long().clamp_max(cap_max)
            for u in range(num_updates):
                idx = idx_all[u]
                do_actor = ((u + 1) % self.policy_frequency) == 0
                res = self._single_update_ops(
                    self.replay.actor_obs[idx],
                    self.replay.critic_obs[idx],
                    self.replay.actions[idx],
                    self.replay.rewards[idx],
                    self.replay.next_actor_obs[idx],
                    self.replay.next_critic_obs[idx],
                    self.replay.dones[idx],
                    self.replay.truncated[idx],
                    do_actor=do_actor,
                    set_to_none=False,
                )
                for k, v in res.items():
                    self._g_metrics[k].copy_(v.view(1))

        s = torch.cuda.Stream(device=self.device)
        self._upd_stream = s
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            _body()
        torch.cuda.synchronize(self.device)
        self._upd_graph = g
        self._upd_graph_n = num_updates

    def _can_use_update_graph(self, num_updates: int) -> bool:
        return (
            self._use_cuda_graph
            and self.replay.size >= self.batch_size
            and num_updates >= 2
            and (num_updates % self.policy_frequency == 0)
            and (self.update_count % self.policy_frequency == 0)
            and self.update_count >= 210 * self.policy_frequency
        )

    def launch_update_batch_async(self, num_updates: int) -> bool:
        """Launch graphed FlashSAC updates on side CUDA stream to overlap with env.step() physics."""
        if not self._can_use_update_graph(num_updates):
            return False
        if self._upd_graph is None or self._upd_graph_n != num_updates:
            self._capture_update_graph(num_updates)
        cur = torch.cuda.current_stream(self.device)
        assert self._upd_stream is not None
        self._upd_stream.wait_stream(cur)
        self.update_count += num_updates
        for m in self._bn_modules:
            m._nbt += num_updates
        with torch.cuda.stream(self._upd_stream):
            self._update_lr()
            self.replay.size_f.fill_(float(self.replay.size))
            self._upd_graph.replay()
        return True

    def finish_update_batch_async(self, need_metrics: bool = False) -> dict[str, float]:
        """Synchronize main stream with side update stream before touching replay/actor."""
        assert self._upd_stream is not None
        torch.cuda.current_stream(self.device).wait_stream(self._upd_stream)
        if not need_metrics:
            return {}
        return {k: float(v.item()) for k, v in self._g_metrics.items()}

    def update_batch(self, num_updates: int, need_metrics: bool = False) -> dict[str, float]:
        if self.replay.size < self.batch_size or num_updates <= 0:
            return {}
        if not self._can_use_update_graph(num_updates):
            metrics: dict[str, float] = {}
            for u in range(num_updates):
                want = need_metrics and (u >= num_updates - self.policy_frequency)
                m = self.update(need_metrics=want)
                if m:
                    metrics.update(m)
            return metrics

        if self._upd_graph is None or self._upd_graph_n != num_updates:
            self._capture_update_graph(num_updates)

        self.update_count += num_updates
        for m in self._bn_modules:
            m._nbt += num_updates
        self._update_lr()
        self.replay.size_f.fill_(float(self.replay.size))
        self._upd_graph.replay()
        if not need_metrics:
            return {}
        return {k: float(v.item()) for k, v in self._g_metrics.items()}

    def state_dict(self) -> dict[str, Any]:
        for m in self._bn_modules:
            with torch.no_grad():
                m.num_batches_tracked.fill_(m._nbt)
        return {
            "actor": self.actor.state_dict(),
            "actor_ema": self.actor_ema.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "log_temp": self.log_temp.detach().cpu(),
            "reward_norm_rms_mean": self.reward_norm.rms.mean.cpu(),
            "reward_norm_rms_var": self.reward_norm.rms.var.cpu(),
            "reward_norm_rms_count": self.reward_norm.rms.count.cpu(),
            "reward_norm_g_r_max": self.reward_norm.g_r_max.cpu(),
            "update_count": self.update_count,
            "actor_obs_dim": self.actor.obs_dim,
            "critic_obs_dim": self.critic.in_norm.weight.shape[1] - self.action_dim,
            "action_dim": self.action_dim,
            "cfg": self.cfg,
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.actor.load_state_dict(sd["actor"])
        self.actor_ema.load_state_dict(sd["actor_ema"])
        self.critic.load_state_dict(sd["critic"])
        self.target_critic.load_state_dict(sd["target_critic"])
        with torch.no_grad():
            self.log_temp.copy_(sd["log_temp"].to(self.device))
            self.reward_norm.rms.mean.copy_(sd["reward_norm_rms_mean"].to(self.device))
            self.reward_norm.rms.var.copy_(sd["reward_norm_rms_var"].to(self.device))
            self.reward_norm.rms.count.copy_(sd["reward_norm_rms_count"].to(self.device))
            self.reward_norm.g_r_max.copy_(sd["reward_norm_g_r_max"].to(self.device))
        self.update_count = int(sd.get("update_count", 0))
