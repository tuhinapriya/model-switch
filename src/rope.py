from __future__ import annotations

import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Qwen3 half-split rotary rotation."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def compute_rope_cos_sin(
    head_dim: int,
    position_ids: torch.Tensor,
    rope_theta: float,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if head_dim % 2:
        raise ValueError("RoPE head dimension must be even")
    position_ids = position_ids.to(device=device, dtype=torch.float64)
    inv_freq = 1.0 / (
        torch.pow(
            torch.tensor(rope_theta, dtype=torch.float64, device=device),
            torch.arange(0, head_dim, 2, dtype=torch.float64, device=device)
            / head_dim,
        )
    )
    angles = position_ids.unsqueeze(-1) * inv_freq
    half_cos = torch.cos(angles)
    half_sin = torch.sin(angles)
    cos = torch.cat((half_cos, half_cos), dim=-1).to(dtype=dtype)
    sin = torch.cat((half_sin, half_sin), dim=-1).to(dtype=dtype)
    return cos, sin


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE to [batch, heads, seq, head_dim]."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (x * cos) + (rotate_half(x) * sin)


def inverse_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply inverse of the Qwen3 half-split RoPE."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (x * cos) - (rotate_half(x) * sin)
