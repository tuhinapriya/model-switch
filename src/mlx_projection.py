"""RoPE-aware cache projection operations for the MLX runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import mlx.core as mx


@dataclass(frozen=True)
class MLXRidgeMap:
    source_layers: tuple[int, ...]
    key_weight: mx.array
    key_bias: mx.array
    value_weight: mx.array
    value_bias: mx.array


def _rotate_half(x: mx.array) -> mx.array:
    first, second = mx.split(x, 2, axis=-1)
    return mx.concatenate((-second, first), axis=-1)


def _rope_cos_sin(length: int, offset: int, head_dim: int, theta: float, dtype):
    positions = mx.arange(offset, offset + length, dtype=mx.float32)[:, None]
    frequencies = mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim
    inv_freq = mx.power(mx.array(theta, dtype=mx.float32), -frequencies)
    angles = positions * inv_freq[None, :]
    # MLX Qwen3 uses non-traditional RoPE: the first and second halves of a
    # head are rotated as pairs. Frequencies therefore repeat by halves
    # ([f0, f1, ..., f0, f1, ...]), not adjacently ([f0, f0, f1, f1, ...]).
    cos_half, sin_half = mx.cos(angles), mx.sin(angles)
    cos = mx.concatenate((cos_half, cos_half), axis=-1).astype(dtype)[None, None, :, :]
    sin = mx.concatenate((sin_half, sin_half), axis=-1).astype(dtype)[None, None, :, :]
    return cos, sin


def inverse_rope(keys: mx.array, offset: int, theta: float = 1_000_000.0) -> mx.array:
    if keys.ndim != 4 or keys.shape[-1] % 2:
        raise ValueError("keys must be [batch, heads, seq, even head_dim]")
    cos, sin = _rope_cos_sin(keys.shape[-2], offset, keys.shape[-1], theta, keys.dtype)
    return keys * cos - _rotate_half(keys) * sin


def apply_rope(keys: mx.array, offset: int, theta: float = 1_000_000.0) -> mx.array:
    if keys.ndim != 4 or keys.shape[-1] % 2:
        raise ValueError("keys must be [batch, heads, seq, even head_dim]")
    cos, sin = _rope_cos_sin(keys.shape[-2], offset, keys.shape[-1], theta, keys.dtype)
    return keys * cos + _rotate_half(keys) * sin


def stack_features(layers: Sequence[mx.array]) -> mx.array:
    if not layers:
        raise ValueError("at least one source layer is required")
    expected = layers[0].shape
    if any(a.ndim != 4 or a.shape != expected for a in layers):
        raise ValueError("source layers must have matching [B, H, S, D] shapes")
    # [B, H, S, D] -> [B, S, H*D], concatenated in layer-major order.
    flattened = [a.transpose(0, 2, 1, 3).reshape(a.shape[0], a.shape[2], -1) for a in layers]
    return mx.concatenate(flattened, axis=-1)


def project_cache_layer(
    source_keys: Sequence[mx.array],
    source_values: Sequence[mx.array],
    mapping: MLXRidgeMap,
    *,
    position_offset: int,
    rope_theta: float = 1_000_000.0,
) -> tuple[mx.array, mx.array]:
    """Map one target layer's selected source layers into target key/value space."""
    src_k = [inverse_rope(source_keys[i], position_offset, rope_theta) for i in mapping.source_layers]
    key_x = stack_features(src_k)
    value_x = stack_features([source_values[i] for i in mapping.source_layers])
    batch, seq, _ = key_x.shape

    key_flat = key_x.reshape(-1, key_x.shape[-1]).astype(mx.float32)
    value_flat = value_x.reshape(-1, value_x.shape[-1]).astype(mx.float32)
    key_y = key_flat @ mapping.key_weight.astype(mx.float32) + mapping.key_bias.astype(mx.float32)
    value_y = value_flat @ mapping.value_weight.astype(mx.float32) + mapping.value_bias.astype(mx.float32)

    target_heads = mapping.key_weight.shape[-1] // source_keys[0].shape[-1]
    head_dim = source_keys[0].shape[-1]
    projected_keys = key_y.reshape(batch, seq, target_heads, head_dim).transpose(0, 2, 1, 3)
    projected_values = value_y.reshape(batch, seq, target_heads, head_dim).transpose(0, 2, 1, 3)
    projected_keys = apply_rope(projected_keys, position_offset, rope_theta)
    return projected_keys, projected_values
