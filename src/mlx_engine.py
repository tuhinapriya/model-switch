"""Token-ledger decode and mid-generation handoff for MLX Qwen3 models."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Sequence

import mlx.core as mx

from mlx_projection import MLXRidgeMap, project_cache_layer
from mlx_runtime import cache_for, cache_kv, cache_length, forward, set_cache_kv


@dataclass
class TokenCacheLedger:
    token_ids: list[int]
    cache_length: int

    def assert_consistent(self) -> None:
        if len(self.token_ids) != self.cache_length:
            raise ValueError(f"ledger/cache mismatch: {len(self.token_ids)} != {self.cache_length}")

    def repair_count(self, suffix_length: int) -> int:
        if suffix_length not in (0, 32, 128):
            raise ValueError("suffix repair must be 0, 32, or 128")
        return max(1, min(suffix_length, self.cache_length))


@dataclass
class Handoff:
    logits: mx.array
    cache: list
    ledger: TokenCacheLedger
    projected_prefix_length: int
    native_recomputed_tokens: int


def _greedy_id(logits: mx.array) -> int:
    return int(mx.argmax(logits[0]).item())


def generate_source_prefix(
    model,
    prompt_ids: Sequence[int],
    generated_tokens: int,
    *,
    stop_id: int | None = None,
) -> tuple[TokenCacheLedger, mx.array, list, float]:
    """Generate a committed source prefix; returned cache covers every ledger ID."""
    if not prompt_ids:
        raise ValueError("prompt_ids cannot be empty")
    cache = cache_for(model)
    logits, cache = forward(model, list(prompt_ids), cache)
    last_emission = time.perf_counter()
    ledger = TokenCacheLedger(list(prompt_ids), cache_length(cache))
    ledger.assert_consistent()
    for _ in range(generated_tokens):
        token_id = _greedy_id(logits)
        if stop_id is not None and token_id == stop_id:
            break
        last_emission = time.perf_counter()
        # Commit only once the sampled token is fed through the source model.
        ledger.token_ids.append(token_id)
        logits, cache = forward(model, [token_id], cache)
        ledger.cache_length = cache_length(cache)
        ledger.assert_consistent()
    return ledger, logits, cache, last_emission


def stateless_handoff(target_model, ledger: TokenCacheLedger) -> Handoff:
    ledger.assert_consistent()
    target_cache = cache_for(target_model)
    logits, target_cache = forward(target_model, ledger.token_ids, target_cache)
    if cache_length(target_cache) != ledger.cache_length:
        raise RuntimeError("stateless target prefill produced the wrong cache length")
    return Handoff(logits, target_cache, ledger, 0, ledger.cache_length)


def projected_handoff(
    source_cache: list,
    target_model,
    ledger: TokenCacheLedger,
    mappings: Sequence[MLXRidgeMap],
    *,
    suffix_length: int = 32,
    rope_theta: float = 1_000_000.0,
) -> Handoff:
    """Project source cache, then natively recompute the configured target suffix."""
    ledger.assert_consistent()
    repair = ledger.repair_count(suffix_length)
    projected_length = ledger.cache_length - repair
    if len(mappings) != len(target_model.layers):
        raise ValueError("one key/value mapper is required for every target layer")
    source_keys, source_values = zip(*(cache_kv(entry) for entry in source_cache))
    sliced_keys = [key[..., :projected_length, :] for key in source_keys]
    sliced_values = [value[..., :projected_length, :] for value in source_values]
    target_cache = cache_for(target_model)

    for target_idx, mapping in enumerate(mappings):
        keys, values = project_cache_layer(
            sliced_keys,
            sliced_values,
            mapping,
            position_offset=0,
            rope_theta=rope_theta,
        )
        set_cache_kv(target_cache[target_idx], keys, values)

    suffix = ledger.token_ids[projected_length:]
    logits, target_cache = forward(target_model, suffix, target_cache)
    target_length = cache_length(target_cache)
    if target_length != ledger.cache_length:
        raise RuntimeError(f"target cache length {target_length} != ledger {ledger.cache_length}")
    return Handoff(logits, target_cache, ledger, projected_length, repair)


def decode_target(
    model,
    handoff: Handoff,
    max_new_tokens: int,
    stop_id: int | None = None,
    initial_token_id: int | None = None,
) -> list[int]:
    """Continue greedy decoding from target logits/cache and update the ledger."""
    generated: list[int] = []
    logits, cache, ledger = handoff.logits, handoff.cache, handoff.ledger
    for index in range(max_new_tokens):
        token_id = initial_token_id if index == 0 and initial_token_id is not None else _greedy_id(logits)
        generated.append(token_id)
        if stop_id is not None and token_id == stop_id:
            break
        ledger.token_ids.append(token_id)
        logits, cache = forward(model, [token_id], cache)
        ledger.cache_length = cache_length(cache)
        ledger.assert_consistent()
    return generated
