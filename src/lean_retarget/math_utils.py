"""SE(3) and SO(3) math utilities in both NumPy and batched PyTorch.

Convention:
- All quaternions are unit [w, x, y, z].
- Quaternion rotation vectors follow shortest-arc (canonical w >= 0).
- Continuous quaternion sign along time trajectories.
"""

from __future__ import annotations

import numpy as np
import torch


# ==============================================================================
# NumPy quaternion & SE(3) operations
# ==============================================================================


def np_quat_normalize(q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    out = np.where(n > eps, q / np.maximum(n, eps), np.array([1.0, 0.0, 0.0, 0.0]))
    return out


def np_quat_conj(q: np.ndarray) -> np.ndarray:
    out = np.asarray(q, dtype=np.float64).copy()
    out[..., 1:] = -out[..., 1:]
    return out


def np_quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def np_quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qvec = q[..., 1:4]
    uv = np.cross(qvec, v)
    uuv = np.cross(qvec, uv)
    return v + 2.0 * (q[..., 0:1] * uv + uuv)


def np_quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = np_quat_normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m = np.empty((*q.shape[:-1], 3, 3), dtype=np.float64)
    m[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    m[..., 0, 1] = 2.0 * (xy - wz)
    m[..., 0, 2] = 2.0 * (xz + wy)
    m[..., 1, 0] = 2.0 * (xy + wz)
    m[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    m[..., 1, 2] = 2.0 * (yz - wx)
    m[..., 2, 0] = 2.0 * (xz - wy)
    m[..., 2, 1] = 2.0 * (yz + wx)
    m[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return m


def np_rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    orig_shape = R.shape[:-2]
    R_flat = R.reshape(-1, 3, 3)
    out = np.empty((R_flat.shape[0], 4), dtype=np.float64)
    for i in range(R_flat.shape[0]):
        m = R_flat[i]
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0.0:
            s = np.sqrt(tr + 1.0) * 2.0
            out[i] = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            out[i] = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            out[i] = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            out[i] = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    return np_quat_normalize(out).reshape(*orig_shape, 4)


def np_quat_canonicalize(q: np.ndarray) -> np.ndarray:
    q = np_quat_normalize(q)
    flip = q[..., 0] < 0.0
    antipodal = q[..., 0] == 0.0
    for c in range(1, 4):
        nz = q[..., c] != 0.0
        flip |= antipodal & nz & (q[..., c] < 0.0)
        antipodal &= ~nz
    return np.where(flip[..., None], -q, q)


def np_quat_continuous_sign(q_seq: np.ndarray) -> np.ndarray:
    q = np_quat_normalize(q_seq).copy()
    if q.shape[0] <= 1:
        return q
    for t in range(1, q.shape[0]):
        dot = np.sum(q[t] * q[t - 1], axis=-1, keepdims=True)
        q[t] = np.where(dot < 0.0, -q[t], q[t])
    return q


def np_quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    q = np_quat_canonicalize(q)
    xyz = q[..., 1:4]
    sin_half = np.linalg.norm(xyz, axis=-1, keepdims=True)
    cos_half = np.clip(q[..., 0:1], -1.0, 1.0)
    angle = 2.0 * np.arctan2(sin_half, cos_half)
    small = sin_half < 1e-8
    scale = np.where(small, 2.0 * np.ones_like(sin_half), angle / np.maximum(sin_half, 1e-12))
    return xyz * scale


def np_rotvec_to_quat(rv: np.ndarray) -> np.ndarray:
    rv = np.asarray(rv, dtype=np.float64)
    theta = np.linalg.norm(rv, axis=-1, keepdims=True)
    half = 0.5 * theta
    small = theta < 1e-8
    sinc = np.where(small, 0.5 - theta * theta / 48.0, np.sin(half) / np.maximum(theta, 1e-12))
    return np_quat_normalize(np.concatenate([np.cos(half), rv * sinc], axis=-1))


def np_quat_angle(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    rel = np_quat_mul(np_quat_conj(q1), q2)
    return np.linalg.norm(np_quat_to_rotvec(rel), axis=-1)


def np_quat_to_rot6d(q: np.ndarray) -> np.ndarray:
    R = np_quat_to_rotmat(q)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def np_slerp(q0: np.ndarray, q1: np.ndarray, t: float | np.ndarray) -> np.ndarray:
    q0 = np_quat_normalize(q0)
    q1 = np_quat_normalize(q1)
    t_arr = np.asarray(t, dtype=np.float64)
    while t_arr.ndim < q0.ndim:
        t_arr = t_arr[..., None]
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    sin_t = np.sin(theta)
    linear = sin_t < 1e-6
    w0 = np.where(linear, 1.0 - t_arr, np.sin((1.0 - t_arr) * theta) / np.maximum(sin_t, 1e-12))
    w1 = np.where(linear, t_arr, np.sin(t_arr * theta) / np.maximum(sin_t, 1e-12))
    return np_quat_normalize(w0 * q0 + w1 * q1)


def np_resample_linear(arr: np.ndarray, src_times: np.ndarray, dst_times: np.ndarray) -> np.ndarray:
    if len(src_times) == 1:
        return np.repeat(arr[:1], len(dst_times), axis=0).astype(np.float64)
    idx = np.searchsorted(src_times, dst_times, side="right") - 1
    idx = np.clip(idx, 0, len(src_times) - 2)
    t0 = src_times[idx]
    t1 = src_times[idx + 1]
    alpha = (dst_times - t0) / np.maximum(t1 - t0, 1e-12)
    alpha = np.clip(alpha, 0.0, 1.0)
    shape = (len(dst_times),) + (1,) * (arr.ndim - 1)
    a = alpha.reshape(shape)
    return ((1.0 - a) * arr[idx] + a * arr[idx + 1]).astype(np.float64)


def np_resample_quat(q_arr: np.ndarray, src_times: np.ndarray, dst_times: np.ndarray) -> np.ndarray:
    q_arr = np_quat_continuous_sign(q_arr)
    if len(src_times) == 1:
        return np.repeat(q_arr[:1], len(dst_times), axis=0)
    idx = np.searchsorted(src_times, dst_times, side="right") - 1
    idx = np.clip(idx, 0, len(src_times) - 2)
    t0 = src_times[idx]
    t1 = src_times[idx + 1]
    alpha = np.clip((dst_times - t0) / np.maximum(t1 - t0, 1e-12), 0.0, 1.0)
    out = np_slerp(q_arr[idx], q_arr[idx + 1], alpha)
    return np_quat_continuous_sign(out)


def np_ang_vel_body_from_quats(q_seq: np.ndarray, dt: float) -> np.ndarray:
    """Body-frame angular velocity omega matching MuJoCo free-joint qvel[3:6]."""
    T = q_seq.shape[0]
    omega = np.zeros((*q_seq.shape[:-1], 3), dtype=np.float64)
    if T < 2:
        return omega
    rel = np_quat_mul(np_quat_conj(q_seq[:-1]), q_seq[1:])
    w_mid = np_quat_to_rotvec(rel) / dt
    if T == 2:
        omega[0] = w_mid[0]
        omega[1] = w_mid[0]
    else:
        omega[0] = w_mid[0]
        omega[-1] = w_mid[-1]
        omega[1:-1] = 0.5 * (w_mid[:-1] + w_mid[1:])
    return omega


def np_ang_vel_world_from_quats(q_seq: np.ndarray, dt: float) -> np.ndarray:
    T = q_seq.shape[0]
    omega = np.zeros((*q_seq.shape[:-1], 3), dtype=np.float64)
    if T < 2:
        return omega
    rel = np_quat_mul(q_seq[1:], np_quat_conj(q_seq[:-1]))
    w_mid = np_quat_to_rotvec(rel) / dt
    if T == 2:
        omega[0] = w_mid[0]
        omega[1] = w_mid[0]
    else:
        omega[0] = w_mid[0]
        omega[-1] = w_mid[-1]
        omega[1:-1] = 0.5 * (w_mid[:-1] + w_mid[1:])
    return omega


# ==============================================================================
# Batched PyTorch quaternion & SE(3) operations
# ==============================================================================


def quat_normalize(q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    n = torch.linalg.norm(q, dim=-1, keepdim=True)
    ident = torch.zeros_like(q)
    ident[..., 0] = 1.0
    return torch.where(n > eps, q / n.clamp_min(eps), ident)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qvec = q[..., 1:4]
    uv = torch.cross(qvec, v, dim=-1)
    uuv = torch.cross(qvec, uv, dim=-1)
    return v + 2.0 * (q[..., :1] * uv + uuv)


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = quat_normalize(q)
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    row1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    row2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def quat_to_rot6d(q: torch.Tensor) -> torch.Tensor:
    R = quat_to_rotmat(q)
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def quat_canonicalize(q: torch.Tensor) -> torch.Tensor:
    q = quat_normalize(q)
    sign = torch.where(q[..., :1] < 0.0, -1.0, 1.0)
    return q * sign


def quat_to_rotvec(q: torch.Tensor) -> torch.Tensor:
    q = quat_canonicalize(q)
    xyz = q[..., 1:4]
    sin_half = torch.linalg.norm(xyz, dim=-1, keepdim=True)
    cos_half = q[..., :1].clamp(-1.0, 1.0)
    angle = 2.0 * torch.atan2(sin_half, cos_half)
    scale = torch.where(
        sin_half < 1e-7,
        torch.full_like(sin_half, 2.0),
        angle / sin_half.clamp_min(1e-12),
    )
    return xyz * scale


def rotvec_to_quat(rv: torch.Tensor) -> torch.Tensor:
    theta = torch.linalg.norm(rv, dim=-1, keepdim=True)
    half = 0.5 * theta
    sinc = torch.where(
        theta < 1e-6,
        0.5 - theta * theta / 48.0,
        torch.sin(half) / theta.clamp_min(1e-12),
    )
    return quat_normalize(torch.cat([torch.cos(half), rv * sinc], dim=-1))


def quat_angle(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    rel = quat_mul(quat_conj(q1), q2)
    return torch.linalg.norm(quat_to_rotvec(rel), dim=-1)


def axis_angle_to_quat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """axis: (..., 3) unit, angle: (...) radians -> (..., 4) wxyz."""
    half = 0.5 * angle.unsqueeze(-1)
    return torch.cat([torch.cos(half), axis * torch.sin(half)], dim=-1)
