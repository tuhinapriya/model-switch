"""Load and validate the pinned quantized Qwen3 pair on Apple Silicon."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import mlx.core as mx

from mlx_runtime import (
    SOURCE_MLX_MODEL,
    TARGET_MLX_MODEL,
    cache_for,
    cache_kv,
    cache_length,
    environment_report,
    forward,
    load_model,
    model_identity,
    validate_pair,
)


# Published file sizes are approximate; leave headroom for tokenizer/config,
# Hub metadata, temporary downloads and model loading.
EXPECTED_DOWNLOAD_GIB = 5.7
RECOMMENDED_FREE_GIB = 7.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Explain why stale lease holders need fencing tokens.")
    parser.add_argument("--context-tokens", type=int, default=8192)
    args = parser.parse_args()

    free_gib = shutil.disk_usage(Path.home()).free / (1024**3)
    print({**environment_report(), "free_disk_gib": round(free_gib, 2)})
    if free_gib < RECOMMENDED_FREE_GIB:
        raise SystemExit(
            f"Need about {RECOMMENDED_FREE_GIB:.1f} GiB free before fetching both pinned "
            f"4-bit models (approximately {EXPECTED_DOWNLOAD_GIB:.1f} GiB of weights). "
            "Free disk space, then rerun."
        )

    source = load_model(SOURCE_MLX_MODEL)
    target = load_model(TARGET_MLX_MODEL)
    validate_pair(source, target)
    print("source", model_identity(source))
    print("target", model_identity(target))

    seed_ids = source.tokenizer.encode(args.prompt)
    prompt_ids = (seed_ids * ((args.context_tokens + len(seed_ids) - 1) // len(seed_ids)))[:args.context_tokens]
    retained_caches = []
    for loaded in (source, target):
        mx.reset_peak_memory()
        logits, cache = forward(loaded.model, prompt_ids, cache_for(loaded.model))
        mx.eval(logits)
        next_id = int(mx.argmax(logits[0]).item())
        retained_caches.append(cache)
        key_sample, value_sample = cache_kv(cache[0])
        print({
            "model": loaded.model_id,
            "prompt_tokens": len(prompt_ids),
            "cache_length": cache_length(cache),
            "key_shape": list(key_sample.shape),
            "value_shape": list(value_sample.shape),
            "key_dtype": str(key_sample.dtype),
            "value_dtype": str(value_sample.dtype),
            "next_token_id": next_id,
            "cache_bytes": sum(c.nbytes for c in cache),
            "active_memory_gib": round(mx.get_active_memory() / (1024**3), 3),
            "peak_memory_gib": round(mx.get_peak_memory() / (1024**3), 3),
        })


if __name__ == "__main__":
    main()
