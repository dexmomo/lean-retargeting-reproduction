"""Fixed 21-keypoint hand skeleton and Eq. (5)/(6) geometric tracking objective.

Matches Appendix A-B:
- Every finger is a chain starting at the wrist (node 0).
- A fingertip has exactly one skeleton neighbor (the last finger joint p),
  so its shape residual is e_i - e_p = (x_robot_i - x_robot_p) - (x_demo_i - x_demo_p).
- Relative weights w_pos + w_hand: 1.0 for each fingertip, 0.1 for wrist, 0 for intermediate joints.
- Equal split except:
  * Sharpa Wave pinky: lower position weight (longer finger).
  * Thumb: lower shape weight (kinematic mismatch).
"""

from __future__ import annotations

import numpy as np
import torch

# Neighbor list in MANO native 21-keypoint order
SKELETON_EDGES: list[tuple[int, int]] = [
    # Index
    (0, 1), (1, 2), (2, 3), (3, 17),
    # Middle
    (0, 4), (4, 5), (5, 6), (6, 18),
    # Pinky
    (0, 7), (7, 8), (8, 9), (9, 20),
    # Ring
    (0, 10), (10, 11), (11, 12), (12, 19),
    # Thumb
    (0, 13), (13, 14), (14, 15), (15, 16),
]

TIP_INDICES = {"thumb": 16, "index": 17, "middle": 18, "ring": 19, "pinky": 20}


def build_skeleton_laplacian(device: str | torch.device = "cuda") -> torch.Tensor:
    """Return L = I - A of shape (21, 21) where A averages skeleton neighbors."""
    adj = np.zeros((21, 21), dtype=np.float64)
    for u, v in SKELETON_EDGES:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    deg = adj.sum(axis=1, keepdims=True)
    A = adj / np.maximum(deg, 1.0)
    L = np.eye(21, dtype=np.float64) - A
    return torch.tensor(L, dtype=torch.float32, device=device)


def build_keypoint_weights(cfg_p1: dict, device: str | torch.device = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """Return (w_pos, w_hand) each of shape (21,) implementing Section III-B / Appendix A-B."""
    w_pos = np.zeros(21, dtype=np.float64)
    w_hand = np.zeros(21, dtype=np.float64)

    wt = float(cfg_p1.get("tip_total_weight", 1.0))
    ww = float(cfg_p1.get("wrist_total_weight", 0.1))
    wpf = float(cfg_p1.get("wrist_pos_fraction", 0.5))
    dpf = float(cfg_p1.get("default_pos_fraction", 0.5))
    pinky_pf = float(cfg_p1.get("pinky_pos_fraction", 0.2))
    thumb_hf = float(cfg_p1.get("thumb_hand_fraction", 0.2))

    # Wrist
    w_pos[0] = ww * wpf
    w_hand[0] = ww * (1.0 - wpf)

    # Fingertips
    for name, idx in TIP_INDICES.items():
        if name == "pinky":
            pf = pinky_pf
        elif name == "thumb":
            pf = 1.0 - thumb_hf
        else:
            pf = dpf
        w_pos[idx] = wt * pf
        w_hand[idx] = wt * (1.0 - pf)

    # Note: intermediate joints (1..15) have w_pos = 0, w_hand = 0 directly,
    # and still enter through the fingertip/wrist shape terms (I - A) E_H.
    return (
        torch.tensor(w_pos, dtype=torch.float32, device=device),
        torch.tensor(w_hand, dtype=torch.float32, device=device),
    )


def eval_eq5_objective_and_gn(
    kp_robot: torch.Tensor,
    kp_demo: torch.Tensor,
    kp_jac: torch.Tensor,
    L: torch.Tensor,
    w_pos: torch.Tensor,
    w_hand: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate Eq. (5) loss, gradient, and Gauss-Newton Hessian for a batch of T frames.

    Args:
        kp_robot: (T, 21, 3)
        kp_demo:  (T, 21, 3)
        kp_jac:   (T, 21, 3, n_v)
        L:        (21, 21) = I - A
        w_pos:    (21,)
        w_hand:   (21,)

    Returns:
        cost: (T,)
        grad: (T, n_v)   (d/dq of 0.5 * cost? No, exact d/dq of E_geom)
        H:    (T, n_v, n_v) (exact Gauss-Newton Hessian of E_geom)
    """
    # E_H: (T, 21, 3)
    E = kp_robot - kp_demo
    # Shape error: S = L @ E -> (T, 21, 3)
    S = torch.einsum("ij,tjc->tic", L, E)
    cost = torch.sum(w_pos[None, :, None] * E * E, dim=(1, 2)) + torch.sum(
        w_hand[None, :, None] * S * S, dim=(1, 2)
    )

    # Position gradient & GN Hessian: 2 * sum_i w_pos_i * J_i^T e_i, 2 * sum_i w_pos_i * J_i^T J_i
    T, K, C, nv = kp_jac.shape
    w_pos_exp = w_pos[None, :, None]
    g_pos = 2.0 * torch.einsum("tkcv,tkc->tv", kp_jac, w_pos_exp * E)
    # Reshape J_pos: (T, 21*3, nv)
    J_flat = kp_jac.reshape(T, K * C, nv)
    sqrt_wp = torch.sqrt(w_pos).repeat_interleave(3)[None, :, None]
    Jw_p = J_flat * sqrt_wp
    H_pos = 2.0 * torch.bmm(Jw_p.transpose(1, 2), Jw_p)

    # Shape Jacobian: J_S = L @ J (only rows with w_hand > 0 matter)
    active_h = (w_hand > 0).nonzero(as_tuple=False).squeeze(-1)
    if active_h.numel() > 0:
        L_act = L[active_h]  # (Ha, 21)
        wh_act = w_hand[active_h]  # (Ha,)
        S_act = S[:, active_h, :]  # (T, Ha, 3)
        J_S = torch.einsum("ak,tkcv->tacv", L_act, kp_jac)  # (T, Ha, 3, nv)
        g_hand = 2.0 * torch.einsum("tacv,tac->tv", J_S, wh_act[None, :, None] * S_act)
        J_S_flat = J_S.reshape(T, active_h.numel() * 3, nv)
        sqrt_wh = torch.sqrt(wh_act).repeat_interleave(3)[None, :, None]
        Jw_h = J_S_flat * sqrt_wh
        H_hand = 2.0 * torch.bmm(Jw_h.transpose(1, 2), Jw_h)
    else:
        g_hand = torch.zeros_like(g_pos)
        H_hand = torch.zeros_like(H_pos)

    return cost, g_pos + g_hand, H_pos + H_hand
