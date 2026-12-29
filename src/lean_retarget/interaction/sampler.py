"""Episode start-frame sampler (Appendix C-D & SuperMimic [15]).

100% zero-sync branchless GPU implementation:
- ZERO `if torch.any(...)`, ZERO `.nonzero()`, ZERO boolean indexing CPU-GPU stalls!
- `update_and_sample_masked(done_mask)` runs with 100% static shapes (CUDA-Graph compatible!).
- Keeps `update_from_finished(env_ids)` and `sample_resets(env_ids)` for unit-test compatibility.
"""

from __future__ import annotations

import math

import torch


class SuperMimicEpisodeSampler:
    """Device-resident zero-sync GPU episode sampler with return-based bin tracking."""

    def __init__(
        self,
        num_frames: int,
        control_dt: float,
        num_envs: int,
        gamma: float = 0.97,
        full_episode_prob: float = 0.10,
        short_horizon_s: float = 5.0,
        bin_duration_s: float = 1.0,
        uniform_ratio: float = 0.50,
        softmax_ratio: float = 0.40,
        ema_softmax_ratio: float = 0.10,
        softmax_temp: float = 25.0,
        return_ema_alpha: float = 0.20,
        weights_ema_alpha: float = 0.10,
        device: str | torch.device = "cuda",
    ) -> None:
        self.num_frames = int(num_frames)
        self.max_start_frame = max(0, self.num_frames - 2)
        self.control_dt = float(control_dt)
        self.num_envs = int(num_envs)
        self.gamma = float(gamma)
        self.full_episode_prob = float(full_episode_prob)
        self.short_horizon_steps = max(1, int(round(short_horizon_s / control_dt)))
        self.bin_len = max(1, int(round(bin_duration_s / control_dt)))
        self.num_bins = max(1, math.ceil(max(1, self.max_start_frame + 1) / self.bin_len))
        self.uniform_ratio = float(uniform_ratio)
        self.softmax_ratio = float(softmax_ratio)
        self.ema_softmax_ratio = float(ema_softmax_ratio)
        self.softmax_temp = float(softmax_temp)
        self.return_ema_alpha = float(return_ema_alpha)
        self.weights_ema_alpha = float(weights_ema_alpha)
        self.device = torch.device(device)

        starts = torch.arange(self.num_bins, dtype=torch.long, device=self.device) * self.bin_len
        ends = torch.minimum(starts + self.bin_len, torch.full_like(starts, self.max_start_frame + 1))
        self.bin_starts = starts
        self.bin_ends = torch.maximum(ends, starts + 1)
        self.bin_spans_f = (self.bin_ends - self.bin_starts).clamp_min(1).float()
        self._unif = torch.full((self.num_bins,), 1.0 / self.num_bins, dtype=torch.float32, device=self.device)
        self._inf_bins = torch.full((self.num_bins,), 1e9, dtype=torch.float32, device=self.device)
        self._zero_bins = torch.zeros(self.num_bins, dtype=torch.float32, device=self.device)

        self.bin_return_ema = torch.zeros(self.num_bins, dtype=torch.float32, device=self.device)
        self.bin_seen = torch.zeros(self.num_bins, dtype=torch.bool, device=self.device)
        self.softmax_ema = torch.full((self.num_bins,), 1.0 / self.num_bins, dtype=torch.float32, device=self.device)
        self.g_max_ema = torch.tensor(0.1, dtype=torch.float32, device=self.device)

        self.start_bin = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.is_full_episode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.ep_disc_return = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.ep_discount = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self.ep_len = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.start_max_disc_sum = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)

    def _safe_softmax_from_returns(self, g_eff: torch.Tensor) -> torch.Tensor:
        g_clean = torch.nan_to_num(g_eff, nan=0.0, posinf=0.0, neginf=0.0)
        g_span = (g_clean.amax() - g_clean.amin()).clamp_min(0.05)
        g_scale = torch.maximum(self.g_max_ema.abs().clamp_min(0.05), g_span)
        logits = (-self.softmax_temp * (g_clean / g_scale)).clamp(-60.0, 60.0)
        logits = logits - logits.amax()
        sm = torch.softmax(logits, dim=0)
        sm = torch.nan_to_num(sm, nan=1.0 / self.num_bins, posinf=1.0 / self.num_bins, neginf=0.0).clamp_min(1e-8)
        return sm / sm.sum().clamp_min(1e-12)

    def get_sampling_probs(self) -> torch.Tensor:
        """Branchless, zero-sync bin sampling distribution over [0..num_bins-1]."""
        any_seen = self.bin_seen.any()
        min_ret = torch.where(self.bin_seen, self.bin_return_ema, self._inf_bins).amin()
        g_eff = torch.where(self.bin_seen, self.bin_return_ema, min_ret)
        sm = self._safe_softmax_from_returns(g_eff)
        ema_clean = torch.nan_to_num(self.softmax_ema, nan=1.0 / self.num_bins).clamp_min(0.0)
        ema_sum = ema_clean.sum()
        ema_clean = torch.where(ema_sum > 1e-12, ema_clean / ema_sum.clamp_min(1e-12), self._unif)
        probs = self.uniform_ratio * self._unif + self.softmax_ratio * sm + self.ema_softmax_ratio * ema_clean
        probs = torch.nan_to_num(probs, nan=1.0 / self.num_bins).clamp_min(1e-6)
        probs = probs / probs.sum().clamp_min(1e-12)
        return torch.where(any_seen, probs, self._unif)

    def _update_bins_branchless(self, bins: torch.Tensor, rets: torch.Tensor, valid_mask: torch.Tensor) -> None:
        valid_f = valid_mask.float()
        rets_clean = torch.where(valid_mask, rets, torch.zeros_like(rets))
        sum_r = torch.zeros(self.num_bins, dtype=torch.float32, device=self.device)
        cnt_r = torch.zeros(self.num_bins, dtype=torch.float32, device=self.device)
        sum_r.scatter_add_(0, bins, rets_clean)
        cnt_r.scatter_add_(0, bins, valid_f)

        updated = cnt_r > 0.0
        any_upd = updated.any()
        mean_r = sum_r / cnt_r.clamp_min(1.0)
        first = ~self.bin_seen
        cand_val = torch.where(
            first,
            mean_r,
            (1.0 - self.return_ema_alpha) * self.bin_return_ema + self.return_ema_alpha * mean_r,
        )
        new_ema_ret = torch.where(updated, cand_val, self.bin_return_ema)
        new_seen = self.bin_seen | updated
        self.bin_return_ema.copy_(new_ema_ret)
        self.bin_seen.copy_(new_seen)

        cur_scale = torch.where(new_seen, new_ema_ret.abs(), self._zero_bins).amax().clamp_min(0.05)
        self.g_max_ema.copy_(torch.where(any_upd, torch.maximum(self.g_max_ema * 0.999, cur_scale), self.g_max_ema))

        min_ret = torch.where(new_seen, new_ema_ret, self._inf_bins).amin()
        g_eff = torch.where(new_seen, new_ema_ret, min_ret)
        sm = self._safe_softmax_from_returns(g_eff)
        new_sm_ema = (1.0 - self.weights_ema_alpha) * self.softmax_ema + self.weights_ema_alpha * sm
        new_sm_ema = new_sm_ema / new_sm_ema.sum().clamp_min(1e-12)
        self.softmax_ema.copy_(torch.where(any_upd, new_sm_ema, self.softmax_ema))

    def _compute_disc_sum(self, frames: torch.Tensor, is_full: torch.Tensor) -> torch.Tensor:
        rem_steps = (self.num_frames - 1 - frames).clamp_min(1)
        max_steps = torch.where(is_full, rem_steps, rem_steps.clamp_max(self.short_horizon_steps))
        if self.gamma < 0.999999:
            disc_sum = (1.0 - torch.pow(float(self.gamma), max_steps.float())) / (1.0 - self.gamma)
        else:
            disc_sum = max_steps.float()
        return disc_sum.clamp_min(1.0)

    def update_and_sample_masked(self, done_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-sync branchless update of finished episodes + sampling of candidate reset frames for all N envs."""
        rets = (self.ep_disc_return / self.start_max_disc_sum.clamp_min(1.0)).clamp(-1.0, 2.0)
        valid = done_mask & torch.isfinite(rets)
        self._update_bins_branchless(self.start_bin, rets, valid)

        N = self.num_envs
        is_full = torch.rand(N, device=self.device) < self.full_episode_prob
        probs = self.get_sampling_probs()
        cdf = torch.cumsum(probs, dim=0)
        u = torch.rand((N, 1), device=self.device)
        sampled_bins = (u >= cdf.unsqueeze(0)).sum(dim=-1).clamp_max(self.num_bins - 1)
        b_s = self.bin_starts[sampled_bins]
        span = self.bin_spans_f[sampled_bins]
        offsets = (torch.rand(N, device=self.device) * span).long()
        frames = (b_s + offsets).clamp_max(self.max_start_frame)
        frames = torch.where(is_full, torch.zeros_like(frames), frames)
        sampled_bins = torch.where(is_full, torch.zeros_like(sampled_bins), sampled_bins)
        disc_sum = self._compute_disc_sum(frames, is_full)

        self.start_bin.copy_(torch.where(done_mask, sampled_bins, self.start_bin))
        self.is_full_episode.copy_(torch.where(done_mask, is_full, self.is_full_episode))
        self.ep_disc_return.masked_fill_(done_mask, 0.0)
        self.ep_discount.masked_fill_(done_mask, 1.0)
        self.ep_len.masked_fill_(done_mask, 0)
        self.start_max_disc_sum.copy_(torch.where(done_mask, disc_sum, self.start_max_disc_sum))
        return frames, is_full

    def update_from_finished(self, env_ids: torch.Tensor, rewards_done_mask: bool = True) -> None:
        """Update per-bin discounted return EMA from episodes that just ended (index-based compat API)."""
        if env_ids.numel() == 0:
            return
        bins = self.start_bin[env_ids]
        rets = (self.ep_disc_return[env_ids] / self.start_max_disc_sum[env_ids].clamp_min(1.0)).clamp(-1.0, 2.0)
        valid = torch.isfinite(rets)
        self._update_bins_branchless(bins, rets, valid)

    def sample_resets(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample start frames & full-episode flags for `env_ids` (index-based compat API)."""
        K = env_ids.numel()
        if K == 0:
            return (
                torch.zeros(0, dtype=torch.long, device=self.device),
                torch.zeros(0, dtype=torch.bool, device=self.device),
            )
        is_full = torch.rand(K, device=self.device) < self.full_episode_prob
        probs = self.get_sampling_probs()
        cdf = torch.cumsum(probs, dim=0)
        u = torch.rand((K, 1), device=self.device)
        sampled_bins = (u >= cdf.unsqueeze(0)).sum(dim=-1).clamp_max(self.num_bins - 1)
        b_s = self.bin_starts[sampled_bins]
        span = self.bin_spans_f[sampled_bins]
        offsets = (torch.rand(K, device=self.device) * span).long()
        frames = (b_s + offsets).clamp_max(self.max_start_frame)
        frames = torch.where(is_full, torch.zeros_like(frames), frames)
        sampled_bins = torch.where(is_full, torch.zeros_like(sampled_bins), sampled_bins)

        self.start_bin[env_ids] = sampled_bins
        self.is_full_episode[env_ids] = is_full
        self.ep_disc_return[env_ids] = 0.0
        self.ep_discount[env_ids] = 1.0
        self.ep_len[env_ids] = 0
        self.start_max_disc_sum[env_ids] = self._compute_disc_sum(frames, is_full)
        return frames, is_full

    def record_step(self, rewards: torch.Tensor) -> torch.Tensor:
        """Accumulate discounted return & episode step count."""
        r_clean = torch.nan_to_num(rewards, nan=0.0, posinf=0.0, neginf=-10.0)
        self.ep_disc_return.add_(self.ep_discount * r_clean)
        self.ep_discount.mul_(self.gamma)
        self.ep_len.add_(1)
        return (~self.is_full_episode) & (self.ep_len >= self.short_horizon_steps)

    def state_dict(self) -> dict:
        return {
            "bin_return_ema": self.bin_return_ema.clone(),
            "bin_seen": self.bin_seen.clone(),
            "softmax_ema": self.softmax_ema.clone(),
            "g_max_ema": self.g_max_ema.clone(),
        }

    def load_state_dict(self, sd: dict) -> None:
        self.bin_return_ema.copy_(sd["bin_return_ema"].to(self.device))
        self.bin_seen.copy_(sd["bin_seen"].to(self.device))
        self.softmax_ema.copy_(sd["softmax_ema"].to(self.device))
        self.g_max_ema.copy_(sd["g_max_ema"].to(self.device))
