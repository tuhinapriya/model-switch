"""Sequential four-strategy comparison on one Apple Silicon MLX device."""

from __future__ import annotations

import statistics
import time
from typing import Callable, Sequence

import mlx.core as mx

from mlx_engine import (
    Handoff,
    TokenCacheLedger,
    decode_target,
    generate_source_prefix,
    projected_handoff,
    stateless_handoff,
)
from mlx_projection import MLXRidgeMap
from mlx_runtime import cache_for, cache_length, forward


def run_four_strategies(
    source_model,
    target_model,
    prompt_ids: Sequence[int],
    *,
    source_prefix_tokens: int,
    continuation_tokens: int,
    mappings: Sequence[MLXRidgeMap] | None = None,
    suffix_length: int = 32,
    stop_id: int | None = None,
    repeats: int = 1,
    progress_callback: Callable[[dict], None] | None = None,
) -> dict:
    """Return token outputs and isolated timing/memory samples.

    Each branch starts from a fresh cache and regenerates the same greedy source
    prefix where required. The handoff clock starts immediately after the last
    emitted source token, before its final source forward/update.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least one")
    if source_prefix_tokens < 0 or continuation_tokens < 0:
        raise ValueError("generation lengths cannot be negative")

    strategies = ("small_only", "large_only", "stateless_escalation", "projected_escalation")
    samples: dict[str, list[dict]] = {name: [] for name in strategies}
    for run_idx in range(repeats):
        branches = list(strategies)
        if run_idx % 2:
            branches.reverse()
        canonical_prefix = None

        for name in branches:
            mx.reset_peak_memory()
            start = time.perf_counter()
            if progress_callback:
                progress_callback({"event": "branch_started", "run": run_idx, "strategy": name})
            handoff: Handoff
            source_output_prefix_tokens = 0
            if name == "large_only":
                target_cache = cache_for(target_model)
                target_logits, target_cache = forward(target_model, list(prompt_ids), target_cache)
                target_ledger = TokenCacheLedger(list(prompt_ids), cache_length(target_cache))
                handoff = Handoff(target_logits, target_cache, target_ledger, 0, len(prompt_ids))
                token_budget = source_prefix_tokens + continuation_tokens
                first_token = int(mx.argmax(handoff.logits[0]).item()) if token_budget else None
                handoff_seconds = time.perf_counter() - start if token_budget else 0.0
                if progress_callback:
                    progress_callback({"event": "handoff_ready", "run": run_idx, "strategy": name,
                                       "handoff_seconds": handoff_seconds, "first_token_id": first_token})
                output = decode_target(target_model, handoff, token_budget, stop_id, first_token)
                boundary_tokens = len(prompt_ids)
            else:
                source_ledger, _, source_cache, source_last_emission = generate_source_prefix(
                    source_model, prompt_ids, source_prefix_tokens, stop_id=stop_id
                )
                emitted_prefix = source_ledger.token_ids[len(prompt_ids):]
                source_output_prefix_tokens = len(emitted_prefix)
                if canonical_prefix is None:
                    canonical_prefix = emitted_prefix
                elif emitted_prefix != canonical_prefix:
                    raise RuntimeError("greedy source prefix changed between isolated branches")

                if name == "small_only":
                    handoff = Handoff(
                        _, source_cache,
                        TokenCacheLedger(list(source_ledger.token_ids), source_ledger.cache_length),
                        0,
                        0,
                    )
                elif name == "stateless_escalation":
                    branch_ledger = TokenCacheLedger(list(source_ledger.token_ids), source_ledger.cache_length)
                    handoff = stateless_handoff(target_model, branch_ledger)
                else:
                    if mappings is None:
                        raise ValueError("projected_escalation requires trained mappings")
                    branch_ledger = TokenCacheLedger(list(source_ledger.token_ids), source_ledger.cache_length)
                    handoff = projected_handoff(
                        source_cache, target_model, branch_ledger, mappings, suffix_length=suffix_length
                    )
                first_token = int(mx.argmax(handoff.logits[0]).item()) if continuation_tokens else None
                handoff_seconds = time.perf_counter() - source_last_emission if continuation_tokens else 0.0
                if progress_callback:
                    progress_callback({"event": "handoff_ready", "run": run_idx, "strategy": name,
                                       "handoff_seconds": handoff_seconds, "first_token_id": first_token,
                                       "source_prefix_tokens": source_output_prefix_tokens})
                output = emitted_prefix + decode_target(
                    source_model if name == "small_only" else target_model,
                    handoff,
                    continuation_tokens,
                    stop_id,
                    first_token,
                )
                boundary_tokens = source_ledger.cache_length

            branch_seconds = time.perf_counter() - start
            peak_memory = mx.get_peak_memory()
            active_memory = mx.get_active_memory()
            end_to_end = branch_seconds
            output_count = len(output)
            samples[name].append({
                "run": run_idx,
                "handoff_to_first_token_seconds": handoff_seconds,
                "branch_seconds": branch_seconds,
                "end_to_end_seconds": end_to_end,
                "generated_token_ids": output,
                "source_output_prefix_tokens": source_output_prefix_tokens,
                "handoff_prefix_tokens": boundary_tokens,
                "projected_prefix_tokens": handoff.projected_prefix_length,
                "native_recomputed_tokens": handoff.native_recomputed_tokens,
                "peak_memory_bytes": peak_memory,
                "active_memory_bytes": active_memory,
                "generated_tokens_per_second_end_to_end": output_count / end_to_end if end_to_end else None,
            })
            if progress_callback:
                progress_callback({
                    "event": "branch_complete",
                    "run": run_idx,
                    "strategy": name,
                    "handoff_to_first_token_seconds": handoff_seconds,
                    "end_to_end_seconds": end_to_end,
                    "generated_token_ids": output,
                    "source_output_prefix_tokens": source_output_prefix_tokens,
                })

    summary = {}
    for name, rows in samples.items():
        handoff_times = [row["handoff_to_first_token_seconds"] for row in rows]
        branch_times = [row["branch_seconds"] for row in rows]
        summary[name] = {
            "samples": len(rows),
            "median_handoff_to_first_token_seconds": statistics.median(handoff_times),
            "p95_handoff_to_first_token_seconds": sorted(handoff_times)[min(len(rows) - 1, int(0.95 * len(rows)))],
            "median_end_to_end_seconds": statistics.median(branch_times),
            "p95_end_to_end_seconds": sorted(branch_times)[min(len(rows) - 1, int(0.95 * len(rows)))],
            "runs": rows,
        }
    return {"runtime": "MLX/Apple Silicon", "strategies": summary}


def capability_gap_recovery(q_small: float, q_large: float, q_projected: float) -> dict:
    """Compute G without hiding zero or negative native capability gaps."""
    denominator = q_large - q_small
    numerator = q_projected - q_small
    if denominator == 0:
        return {"g": None, "numerator": numerator, "denominator": denominator, "reason": "zero denominator"}
    if denominator < 0:
        return {
            "g": None,
            "numerator": numerator,
            "denominator": denominator,
            "reason": "negative native capability gap; recovery is not meaningful",
        }
    return {"g": numerator / denominator, "numerator": numerator, "denominator": denominator}


def handoff_speedup(stateless_seconds: float, projected_seconds: float) -> float | None:
    if stateless_seconds < 0 or projected_seconds <= 0:
        raise ValueError("timings must be non-negative, with projected time > 0")
    return stateless_seconds / projected_seconds
