"""Bounded-batch ridge calibration primitives for Apple MLX."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import mlx.core as mx
import numpy as np

from mlx_projection import MLXRidgeMap
from mlx_projection import inverse_rope, stack_features
from mlx_runtime import cache_for, cache_kv, forward


class StreamingRidge:
    """FP32 sufficient statistics; calibration batches are released each update."""

    def __init__(self, feature_dim: int, target_dim: int):
        if feature_dim <= 0 or target_dim <= 0:
            raise ValueError("feature and target dimensions must be positive")
        self.feature_dim = feature_dim
        self.target_dim = target_dim
        self.count = 0
        self.sum_x = mx.zeros((feature_dim,), dtype=mx.float32)
        self.sum_y = mx.zeros((target_dim,), dtype=mx.float32)
        self.sum_xx = mx.zeros((feature_dim, feature_dim), dtype=mx.float32)
        self.sum_xy = mx.zeros((feature_dim, target_dim), dtype=mx.float32)

    def update(self, x: mx.array, y: mx.array) -> None:
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise ValueError("x and y must be rank-2 batches with matching row count")
        if x.shape[1] != self.feature_dim or y.shape[1] != self.target_dim:
            raise ValueError("x/y feature dimensions do not match this accumulator")
        x, y = x.astype(mx.float32), y.astype(mx.float32)
        self.count += x.shape[0]
        self.sum_x = self.sum_x + mx.sum(x, axis=0)
        self.sum_y = self.sum_y + mx.sum(y, axis=0)
        self.sum_xx = self.sum_xx + x.T @ x
        self.sum_xy = self.sum_xy + x.T @ y
        # Force this batch's statistics to be realized before accepting the next.
        mx.eval(self.sum_x, self.sum_y, self.sum_xx, self.sum_xy)

    def solve(self, l2_reg: float, centered: bool = True) -> tuple[mx.array, mx.array]:
        if self.count == 0:
            raise ValueError("cannot solve with no calibration rows")
        if l2_reg < 0:
            raise ValueError("l2_reg must be non-negative")
        if centered:
            mean_x = self.sum_x / self.count
            mean_y = self.sum_y / self.count
            gram = self.sum_xx - self.count * mx.outer(mean_x, mean_x)
            cross = self.sum_xy - self.count * mx.outer(mean_x, mean_y)
        else:
            mean_x = mx.zeros_like(self.sum_x)
            mean_y = mx.zeros_like(self.sum_y)
            gram, cross = self.sum_xx, self.sum_xy
        system = gram + l2_reg * mx.eye(self.feature_dim, dtype=mx.float32)
        # MLX 0.32.5 has no GPU kernel for linalg.solve. NumPy is linked to
        # Apple's Accelerate on macOS; solving via mx.linalg.solve here was
        # prohibitively slow for the 4K-wide systems produced by k=4.
        mx.eval(system, cross, mean_x, mean_y)
        weight_np = np.linalg.solve(np.asarray(system), np.asarray(cross))
        bias_np = np.asarray(mean_y) - np.asarray(mean_x) @ weight_np
        weight, bias = mx.array(weight_np), mx.array(bias_np)
        mx.eval(weight, bias)
        if not bool(mx.all(mx.isfinite(weight)).item()) or not bool(mx.all(mx.isfinite(bias)).item()):
            raise RuntimeError("non-finite ridge coefficients")
        return weight, bias


@dataclass(frozen=True)
class LayerCalibration:
    source_layers: tuple[int, ...]
    key_weight: mx.array
    key_bias: mx.array
    value_weight: mx.array
    value_bias: mx.array

    def as_projection(self) -> MLXRidgeMap:
        return MLXRidgeMap(
            source_layers=self.source_layers,
            key_weight=self.key_weight,
            key_bias=self.key_bias,
            value_weight=self.value_weight,
            value_bias=self.value_bias,
        )


def fit_layer(
    source_layers: Iterable[int],
    key_accumulator: StreamingRidge,
    value_accumulator: StreamingRidge,
    l2_reg: float = 1e-4,
) -> LayerCalibration:
    selected = tuple(source_layers)
    kw, kb = key_accumulator.solve(l2_reg)
    vw, vb = value_accumulator.solve(l2_reg)
    return LayerCalibration(selected, kw, kb, vw, vb)


class _ErrorStats:
    def __init__(self):
        self.sse = mx.array(0.0, dtype=mx.float32)
        self.sum_y = mx.array(0.0, dtype=mx.float32)
        self.sum_y2 = mx.array(0.0, dtype=mx.float32)
        self.count = 0

    def update(self, prediction: mx.array, target: mx.array) -> None:
        prediction = prediction.astype(mx.float32)
        target = target.astype(mx.float32)
        self.sse = self.sse + mx.sum((prediction - target) ** 2)
        self.sum_y = self.sum_y + mx.sum(target)
        self.sum_y2 = self.sum_y2 + mx.sum(target**2)
        self.count += target.size

    def result(self) -> dict:
        denominator = self.sum_y2 - (self.sum_y**2 / self.count)
        mx.eval(self.sse, denominator)
        mse = float((self.sse / self.count).item())
        denom = float(denominator.item())
        return {"mse": mse, "r2": 1.0 - float(self.sse.item()) / denom if denom > 0 else None}


def _paired_caches(source_model, target_model, token_ids: list[int]):
    source_logits, source_cache = forward(source_model, token_ids, cache_for(source_model))
    target_logits, target_cache = forward(target_model, token_ids, cache_for(target_model))
    mx.eval(source_logits, target_logits)
    if source_cache[0].offset != target_cache[0].offset:
        raise RuntimeError("source and target calibration cache lengths differ")
    return source_cache, target_cache


def _features_for_target(source_cache, target_cache, selected: tuple[int, ...], target_layer: int):
    source_keys, source_values = zip(*(cache_kv(entry) for entry in source_cache))
    target_key, target_value = cache_kv(target_cache[target_layer])
    length = int(target_key.shape[-2])
    source_content_keys = [inverse_rope(source_keys[i], 0) for i in selected]
    target_content_key = inverse_rope(target_key, 0)
    x_key = stack_features(source_content_keys).reshape(-1, len(selected) * source_keys[0].shape[1] * source_keys[0].shape[-1])
    x_value = stack_features([source_values[i] for i in selected]).reshape(-1, len(selected) * source_values[0].shape[1] * source_values[0].shape[-1])
    y_key = target_content_key.transpose(0, 2, 1, 3).reshape(length, -1)
    y_value = target_value.transpose(0, 2, 1, 3).reshape(length, -1)
    return x_key, x_value, y_key, y_value


def calibrate_pair(
    source_model,
    target_model,
    training_token_sequences: Iterable[list[int]],
    validation_token_sequences: Iterable[list[int]],
    source_layers_by_target: Iterable[Iterable[int]],
    *,
    l2_reg: float = 1e-4,
) -> tuple[list[LayerCalibration], list[dict]]:
    """Fit separate key/value maps for each target layer from paired MLX caches.

    Callers provide source-layer selections (for example, after predictive-R²
    selection on a separate subset). Both model caches are streamed one sequence
    at a time; only sufficient statistics remain resident between examples.
    """
    layer_selections = [tuple(layers) for layers in source_layers_by_target]
    target_layer_count = len(target_model.layers)
    if len(layer_selections) != target_layer_count:
        raise ValueError(f"expected {target_layer_count} source-layer selections")
    if any(not layers for layers in layer_selections):
        raise ValueError("every target layer needs at least one selected source layer")
    for layers in layer_selections:
        if any(i < 0 or i >= len(source_model.layers) for i in layers):
            raise ValueError("selected source layer index out of range")

    kv_dim = target_model.args.num_key_value_heads * target_model.args.head_dim
    key_accumulators, value_accumulators = [], []
    for selected in layer_selections:
        feature_dim = len(selected) * source_model.args.num_key_value_heads * source_model.args.head_dim
        key_accumulators.append(StreamingRidge(feature_dim, kv_dim))
        value_accumulators.append(StreamingRidge(feature_dim, kv_dim))

    train_count = 0
    training = list(training_token_sequences)
    for sequence_index, token_ids in enumerate(training, start=1):
        if not token_ids:
            continue
        source_cache, target_cache = _paired_caches(source_model, target_model, token_ids)
        for target_layer, selected in enumerate(layer_selections):
            xk, xv, yk, yv = _features_for_target(source_cache, target_cache, selected, target_layer)
            key_accumulators[target_layer].update(xk, yk)
            value_accumulators[target_layer].update(xv, yv)
        train_count += 1
        del source_cache, target_cache
        if sequence_index % 25 == 0 or sequence_index == len(training):
            print(f"Fitted cache statistics: {sequence_index}/{len(training)} training sequences", flush=True)
    if train_count == 0:
        raise ValueError("no non-empty training token sequences")

    calibrations = []
    for i, selected in enumerate(layer_selections):
        print(f"Solving ridge maps: target layer {i + 1}/{target_layer_count}", flush=True)
        calibrations.append(fit_layer(selected, key_accumulators[i], value_accumulators[i], l2_reg))
    deployment = [
        LayerCalibration(
            item.source_layers,
            item.key_weight.astype(mx.bfloat16),
            item.key_bias.astype(mx.bfloat16),
            item.value_weight.astype(mx.bfloat16),
            item.value_bias.astype(mx.bfloat16),
        )
        for item in calibrations
    ]
    mx.eval(*[x for item in deployment for x in (item.key_weight, item.key_bias, item.value_weight, item.value_bias)])

    metrics = [
        {"target_layer": i, "key": {"float32": _ErrorStats(), "bfloat16": _ErrorStats()},
         "value": {"float32": _ErrorStats(), "bfloat16": _ErrorStats()}}
        for i in range(target_layer_count)
    ]
    val_count = 0
    validation = list(validation_token_sequences)
    for sequence_index, token_ids in enumerate(validation, start=1):
        if not token_ids:
            continue
        source_cache, target_cache = _paired_caches(source_model, target_model, token_ids)
        for i, selected in enumerate(layer_selections):
            xk, xv, yk, yv = _features_for_target(source_cache, target_cache, selected, i)
            for label, calibration in (("float32", calibrations[i]), ("bfloat16", deployment[i])):
                pk = xk.astype(mx.float32) @ calibration.key_weight.astype(mx.float32) + calibration.key_bias.astype(mx.float32)
                pv = xv.astype(mx.float32) @ calibration.value_weight.astype(mx.float32) + calibration.value_bias.astype(mx.float32)
                metrics[i]["key"][label].update(pk, yk)
                metrics[i]["value"][label].update(pv, yv)
        val_count += 1
        del source_cache, target_cache
        if sequence_index % 16 == 0 or sequence_index == len(validation):
            print(f"Validated cache maps: {sequence_index}/{len(validation)} sequences", flush=True)
    if val_count == 0:
        raise ValueError("no non-empty validation token sequences")

    report = []
    for item in metrics:
        report.append({
            "target_layer": item["target_layer"],
            "source_layers": list(layer_selections[item["target_layer"]]),
            "key": {kind: stats.result() for kind, stats in item["key"].items()},
            "value": {kind: stats.result() for kind, stats in item["value"].items()},
        })
    return deployment, report


def validate_next_token_agreement(
    source_model,
    target_model,
    token_sequences: Iterable[list[int]],
    mappings: list[LayerCalibration],
    *,
    suffix_length: int = 32,
) -> dict:
    """Compare target-native and projected-cache next-token logits on held-out text."""
    from mlx_engine import TokenCacheLedger, projected_handoff

    matches = source_matches = count = 0
    cosines = []
    for token_ids in token_sequences:
        if len(token_ids) <= suffix_length:
            continue
        source_logits, source_cache = forward(source_model, token_ids, cache_for(source_model))
        target_logits, _ = forward(target_model, token_ids, cache_for(target_model))
        ledger = TokenCacheLedger(list(token_ids), len(token_ids))
        projected = projected_handoff(
            source_cache,
            target_model,
            ledger,
            [item.as_projection() for item in mappings],
            suffix_length=suffix_length,
        )
        projected_logits = projected.logits[0].astype(mx.float32)
        target_vector = target_logits[0].astype(mx.float32)
        source_vector = source_logits[0].astype(mx.float32)
        matches += int(mx.argmax(projected_logits).item() == mx.argmax(target_vector).item())
        source_matches += int(mx.argmax(source_vector).item() == mx.argmax(target_vector).item())
        cosine = mx.sum(projected_logits * target_vector) / (
            mx.linalg.norm(projected_logits) * mx.linalg.norm(target_vector) + 1e-12
        )
        cosines.append(float(cosine.item()))
        count += 1
        del source_cache, projected
    agreement = matches / count if count else None
    source_agreement = source_matches / count if count else None
    return {
        "sequences": count,
        "projected_top1_agreement": agreement,
        "source_top1_agreement": source_agreement,
        "mean_logit_cosine": sum(cosines) / len(cosines) if cosines else None,
        "passed": count >= 32 and agreement is not None and agreement >= 0.70,
        "gate": "at least 70% projected/native next-token agreement over 32+ held-out sequences",
    }


def select_topk_source_layers(
    source_model,
    target_model,
    training_token_sequences: Iterable[list[int]],
    validation_token_sequences: Iterable[list[int]],
    target_layer: int,
    k: int = 4,
    *,
    l2_reg: float = 1e-4,
) -> tuple[list[int], list[dict]]:
    """Select source layers by held-out key/value predictive R².

    This bounded-memory implementation makes one paired model pass per sequence,
    then updates candidate-layer statistics for the requested target layer.
    """
    n_source_layers = len(source_model.layers)
    if not (0 <= target_layer < len(target_model.layers)):
        raise ValueError("target_layer index out of range")
    if not (1 <= k <= n_source_layers):
        raise ValueError("k must be between 1 and the source layer count")
    train = [ids for ids in training_token_sequences if ids]
    validation = [ids for ids in validation_token_sequences if ids]
    if not train or not validation:
        raise ValueError("selection needs non-empty train and validation sequences")

    dim = source_model.args.num_key_value_heads * source_model.args.head_dim
    target_dim = target_model.args.num_key_value_heads * target_model.args.head_dim
    key_accumulators = [StreamingRidge(dim, target_dim) for _ in range(n_source_layers)]
    value_accumulators = [StreamingRidge(dim, target_dim) for _ in range(n_source_layers)]
    for ids in train:
        source_cache, target_cache = _paired_caches(source_model, target_model, ids)
        for source_layer in range(n_source_layers):
            xk, xv, yk, yv = _features_for_target(source_cache, target_cache, (source_layer,), target_layer)
            key_accumulators[source_layer].update(xk, yk)
            value_accumulators[source_layer].update(xv, yv)
        del source_cache, target_cache

    fitted = [
        (key_accumulators[layer].solve(l2_reg), value_accumulators[layer].solve(l2_reg))
        for layer in range(n_source_layers)
    ]
    key_stats = [_ErrorStats() for _ in range(n_source_layers)]
    value_stats = [_ErrorStats() for _ in range(n_source_layers)]
    for ids in validation:
        source_cache, target_cache = _paired_caches(source_model, target_model, ids)
        for source_layer, ((key_weight, key_bias), (value_weight, value_bias)) in enumerate(fitted):
            xk, xv, yk, yv = _features_for_target(source_cache, target_cache, (source_layer,), target_layer)
            key_prediction = xk.astype(mx.float32) @ key_weight + key_bias
            value_prediction = xv.astype(mx.float32) @ value_weight + value_bias
            key_stats[source_layer].update(key_prediction, yk)
            value_stats[source_layer].update(value_prediction, yv)
        del source_cache, target_cache

    scores = []
    for source_layer in range(n_source_layers):
        key_r2 = key_stats[source_layer].result()["r2"]
        value_r2 = value_stats[source_layer].result()["r2"]
        score = (key_r2 + value_r2) / 2 if key_r2 is not None and value_r2 is not None else float("-inf")
        scores.append({
            "source_layer": source_layer,
            "key_r2": key_r2,
            "value_r2": value_r2,
            "mean_r2": score,
        })

    ranked = sorted(scores, key=lambda item: item["mean_r2"], reverse=True)
    selected = sorted(item["source_layer"] for item in ranked[:k])
    return selected, ranked


def save_calibrations(path: str | Path, calibrations: list[LayerCalibration], metadata: dict) -> None:
    """Save BF16 deployment weights and calibration provenance in one safetensors file."""
    arrays = {}
    layer_sources = []
    for index, item in enumerate(calibrations):
        arrays[f"layer_{index}.key_weight"] = item.key_weight.astype(mx.bfloat16)
        arrays[f"layer_{index}.key_bias"] = item.key_bias.astype(mx.bfloat16)
        arrays[f"layer_{index}.value_weight"] = item.value_weight.astype(mx.bfloat16)
        arrays[f"layer_{index}.value_bias"] = item.value_bias.astype(mx.bfloat16)
        layer_sources.append(list(item.source_layers))
    details = {**metadata, "target_layer_count": len(calibrations), "source_layers_by_target": layer_sources}
    mx.save_safetensors(str(path), arrays, metadata={"calibration": json.dumps(details, sort_keys=True)})


def load_calibrations(path: str | Path) -> tuple[list[LayerCalibration], dict]:
    arrays, safetensors_metadata = mx.load(str(path), return_metadata=True)
    if "calibration" not in safetensors_metadata:
        raise ValueError("calibration metadata missing from mapping artifact")
    metadata = json.loads(safetensors_metadata["calibration"])
    count = int(metadata["target_layer_count"])
    selections = metadata["source_layers_by_target"]
    if len(selections) != count:
        raise ValueError("mapping artifact layer metadata is inconsistent")
    calibrations = []
    for index, selected in enumerate(selections):
        prefix = f"layer_{index}."
        calibrations.append(LayerCalibration(
            tuple(selected),
            arrays[prefix + "key_weight"],
            arrays[prefix + "key_bias"],
            arrays[prefix + "value_weight"],
            arrays[prefix + "value_bias"],
        ))
    return calibrations, metadata
