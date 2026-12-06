from __future__ import annotations

from collections.abc import Sequence

import torch

from calibrate import RidgeSolution, predict_linear


def _validate_kv_tensor(name: str, tensor: torch.Tensor) -> None:
    if tensor.ndim != 4:
        raise ValueError(f"{name} must be [batch, kv_heads, seq, head_dim]")


def stack_full_head_features(selected_layers: Sequence[torch.Tensor]) -> torch.Tensor:
    if not selected_layers:
        raise ValueError("selected_layers must be non-empty")
    for idx, layer_tensor in enumerate(selected_layers):
        _validate_kv_tensor(f"selected_layers[{idx}]", layer_tensor)
    ref_shape = selected_layers[0].shape
    for layer_tensor in selected_layers[1:]:
        if layer_tensor.shape != ref_shape:
            raise ValueError("all selected layers must share identical shape")

    flattened = [layer.permute(0, 2, 1, 3).reshape(ref_shape[0], ref_shape[2], -1) for layer in selected_layers]
    return torch.cat(flattened, dim=-1)


def project_full_head(
    selected_layers: Sequence[torch.Tensor],
    solution: RidgeSolution,
    kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    features = stack_full_head_features(selected_layers)
    batch, seq, feature_dim = features.shape
    expected_target_dim = kv_heads * head_dim
    if solution.weight.shape != (feature_dim, expected_target_dim):
        raise ValueError(
            "projection weight shape mismatch: "
            f"{tuple(solution.weight.shape)} != {(feature_dim, expected_target_dim)}"
        )
    projected = predict_linear(features.reshape(-1, feature_dim), solution)
    return projected.reshape(batch, seq, kv_heads, head_dim).permute(0, 2, 1, 3).contiguous()


def stack_head_local_features(selected_layers: Sequence[torch.Tensor], head_idx: int) -> torch.Tensor:
    if not selected_layers:
        raise ValueError("selected_layers must be non-empty")
    for idx, layer_tensor in enumerate(selected_layers):
        _validate_kv_tensor(f"selected_layers[{idx}]", layer_tensor)
        if not (0 <= head_idx < layer_tensor.shape[1]):
            raise ValueError(f"head_idx {head_idx} out of range for selected_layers[{idx}]")

    ref_shape = selected_layers[0].shape
    for layer_tensor in selected_layers[1:]:
        if layer_tensor.shape != ref_shape:
            raise ValueError("all selected layers must share identical shape")

    flattened = [layer[:, head_idx, :, :] for layer in selected_layers]
    return torch.cat(flattened, dim=-1)


def project_head_local(
    selected_layers: Sequence[torch.Tensor],
    solutions_by_head: Sequence[RidgeSolution],
) -> torch.Tensor:
    if not selected_layers:
        raise ValueError("selected_layers must be non-empty")
    kv_heads = selected_layers[0].shape[1]
    head_dim = selected_layers[0].shape[3]
    if len(solutions_by_head) != kv_heads:
        raise ValueError(f"expected {kv_heads} head-local solutions, got {len(solutions_by_head)}")

    output_heads: list[torch.Tensor] = []
    for head_idx in range(kv_heads):
        features = stack_head_local_features(selected_layers, head_idx)
        batch, seq, feature_dim = features.shape
        solution = solutions_by_head[head_idx]
        if solution.weight.shape != (feature_dim, head_dim):
            raise ValueError(
                f"head {head_idx} weight shape mismatch: "
                f"{tuple(solution.weight.shape)} != {(feature_dim, head_dim)}"
            )
        projected = predict_linear(features.reshape(-1, feature_dim), solution).reshape(batch, seq, head_dim)
        output_heads.append(projected)

    return torch.stack(output_heads, dim=1)
