from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch


@dataclass(frozen=True)
class RidgeSolveConfig:
    l2_reg: float
    centered: bool = True
    solve_dtype: torch.dtype = torch.float64


@dataclass(frozen=True)
class ProjectionMetadata:
    source_layer_indices: tuple[int, ...]
    feature_order: str
    centered: bool
    l2_reg: float


@dataclass(frozen=True)
class RidgeSolution:
    weight: torch.Tensor
    bias: torch.Tensor
    metadata: ProjectionMetadata

    def to_bfloat16(self) -> "RidgeSolution":
        return RidgeSolution(
            weight=self.weight.to(torch.bfloat16),
            bias=self.bias.to(torch.bfloat16),
            metadata=self.metadata,
        )


class StreamingRidgeAccumulator:
    """Accumulates sufficient statistics for streaming ridge calibration."""

    def __init__(self, feature_dim: int, target_dim: int, device: torch.device | str = "cpu"):
        self.feature_dim = feature_dim
        self.target_dim = target_dim
        self.device = torch.device(device)
        self.count = 0
        self.sum_x = torch.zeros(feature_dim, dtype=torch.float64, device=self.device)
        self.sum_y = torch.zeros(target_dim, dtype=torch.float64, device=self.device)
        self.sum_xx = torch.zeros(feature_dim, feature_dim, dtype=torch.float64, device=self.device)
        self.sum_xy = torch.zeros(feature_dim, target_dim, dtype=torch.float64, device=self.device)

    def update(self, x: torch.Tensor, y: torch.Tensor) -> None:
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError("x and y must be rank-2 [batch, dim] tensors")
        if x.shape[0] != y.shape[0]:
            raise ValueError("x and y must have matching batch dimension")
        if x.shape[1] != self.feature_dim:
            raise ValueError(f"x feature_dim mismatch: {x.shape[1]} != {self.feature_dim}")
        if y.shape[1] != self.target_dim:
            raise ValueError(f"y target_dim mismatch: {y.shape[1]} != {self.target_dim}")

        x64 = x.to(dtype=torch.float64, device=self.device)
        y64 = y.to(dtype=torch.float64, device=self.device)
        self.count += x64.shape[0]
        self.sum_x += x64.sum(dim=0)
        self.sum_y += y64.sum(dim=0)
        self.sum_xx += x64.transpose(0, 1) @ x64
        self.sum_xy += x64.transpose(0, 1) @ y64

    def solve(
        self,
        config: RidgeSolveConfig,
        source_layer_indices: Iterable[int],
        feature_order: str,
    ) -> RidgeSolution:
        if self.count <= 0:
            raise ValueError("cannot solve ridge system with zero samples")
        if config.l2_reg < 0:
            raise ValueError("l2_reg must be non-negative")

        if config.centered:
            mean_x = self.sum_x / self.count
            mean_y = self.sum_y / self.count
            g = self.sum_xx - self.count * torch.outer(mean_x, mean_x)
            c = self.sum_xy - self.count * torch.outer(mean_x, mean_y)
        else:
            mean_x = torch.zeros_like(self.sum_x)
            mean_y = torch.zeros_like(self.sum_y)
            g = self.sum_xx
            c = self.sum_xy

        ridge = torch.eye(self.feature_dim, dtype=torch.float64, device=self.device) * config.l2_reg
        lhs = (g + ridge).to(config.solve_dtype)
        rhs = c.to(config.solve_dtype)
        weight = torch.linalg.solve(lhs, rhs).to(torch.float32)
        bias = (mean_y - mean_x @ weight.to(torch.float64)).to(torch.float32)

        if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
            raise RuntimeError("non-finite ridge coefficients detected")

        metadata = ProjectionMetadata(
            source_layer_indices=tuple(source_layer_indices),
            feature_order=feature_order,
            centered=config.centered,
            l2_reg=config.l2_reg,
        )
        return RidgeSolution(weight=weight, bias=bias, metadata=metadata)


def mean_squared_error(prediction: torch.Tensor, target: torch.Tensor) -> float:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    mse = torch.mean((prediction.to(torch.float64) - target.to(torch.float64)) ** 2)
    return float(mse.item())


def r2_score(prediction: torch.Tensor, target: torch.Tensor) -> float:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    target64 = target.to(torch.float64)
    ss_res = torch.sum((target64 - prediction.to(torch.float64)) ** 2)
    target_mean = target64.mean(dim=0, keepdim=True)
    ss_tot = torch.sum((target64 - target_mean) ** 2)
    if ss_tot <= 0:
        return float("nan")
    return float((1.0 - (ss_res / ss_tot)).item())


def predict_linear(x: torch.Tensor, solution: RidgeSolution) -> torch.Tensor:
    work_dtype = solution.weight.dtype
    prediction = (x.to(work_dtype) @ solution.weight) + solution.bias.to(work_dtype)
    return prediction.to(torch.float32)


def select_topk_layers_by_predictive_r2(
    candidate_features: list[torch.Tensor],
    target: torch.Tensor,
    k: int,
    l2_reg: float = 1e-4,
) -> list[int]:
    if k <= 0:
        raise ValueError("k must be positive")
    if not candidate_features:
        raise ValueError("candidate_features cannot be empty")
    if k > len(candidate_features):
        raise ValueError("k cannot exceed candidate feature count")
    if target.ndim != 2:
        raise ValueError("target must be [batch, dim]")

    scores: list[tuple[int, float]] = []
    for idx, x in enumerate(candidate_features):
        if x.ndim != 2 or x.shape[0] != target.shape[0]:
            raise ValueError("all candidate features must be [batch, dim] with matching batch size")
        acc = StreamingRidgeAccumulator(feature_dim=x.shape[1], target_dim=target.shape[1], device=x.device)
        acc.update(x, target)
        solution = acc.solve(
            RidgeSolveConfig(l2_reg=l2_reg, centered=True),
            source_layer_indices=(idx,),
            feature_order="layer_major",
        )
        prediction = predict_linear(x, solution)
        score = r2_score(prediction, target)
        scores.append((idx, score))

    scores.sort(key=lambda item: item[1], reverse=True)
    selected = [idx for idx, _ in scores[:k]]
    selected.sort()
    return selected
