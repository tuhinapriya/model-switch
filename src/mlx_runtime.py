"""Apple Silicon model/cache adapter for the Mac-first prototype.

MLX models use [batch, kv_heads, sequence, head_dim] caches. Qwen3 cache keys
are post-Q/K-RMSNorm and post-RoPE, matching the projection contract in the
spec. Keep this adapter separate from the original CUDA/PyTorch loader.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import KVCache, make_prompt_cache


SOURCE_MLX_MODEL = "mlx-community/Qwen3-1.7B-4bit"
TARGET_MLX_MODEL = "mlx-community/Qwen3-8B-4bit"
SOURCE_MLX_REVISION = "3b1b1768f8f8cf8351c712464f906e86c2b8269e"
TARGET_MLX_REVISION = "545dc4251c05440727734bcd94334791f6ab0192"


@dataclass
class LoadedModel:
    model_id: str
    model: Any
    tokenizer: Any


def load_model(model_id: str) -> LoadedModel:
    """Load an MLX-format model; model files are fetched from the HF Hub."""
    revision = {
        SOURCE_MLX_MODEL: SOURCE_MLX_REVISION,
        TARGET_MLX_MODEL: TARGET_MLX_REVISION,
    }.get(model_id)
    model, tokenizer = load(model_id, revision=revision)
    return LoadedModel(model_id, model, tokenizer)


def cache_for(model: Any) -> list[KVCache]:
    return make_prompt_cache(model)


def forward(model: Any, token_ids: list[int] | mx.array, cache: list[Any] | None = None):
    """Run a prefill/decode step and return last-token logits plus the cache."""
    ids = mx.array(token_ids)
    if ids.ndim == 1:
        ids = ids[None, :]
    cache = cache if cache is not None else cache_for(model)
    logits = model(ids, cache=cache)
    mx.eval(logits)
    return logits[:, -1, :], cache


def cache_kv(cache_entry: Any) -> tuple[mx.array, mx.array]:
    """Return the valid (unpadded) key/value prefix for one layer."""
    if not hasattr(cache_entry, "keys_and_values"):
        raise TypeError(f"Unsupported MLX cache type: {type(cache_entry).__name__}")
    keys, values = cache_entry.keys_and_values()
    return keys, values


def cache_length(cache: list[Any]) -> int:
    if not cache:
        return 0
    lengths = {int(entry.offset) for entry in cache}
    if len(lengths) != 1:
        raise RuntimeError(f"cache layer offsets disagree: {sorted(lengths)}")
    return lengths.pop()


def set_cache_kv(cache_entry: KVCache, keys: mx.array, values: mx.array) -> None:
    """Install projected valid KV arrays into an MLX cache entry."""
    if keys.ndim != 4 or values.ndim != 4:
        raise ValueError("KV tensors must have [batch, heads, seq, head_dim] shape")
    if keys.shape[:3] != values.shape[:3]:
        raise ValueError("key/value batch, head and sequence dimensions must match")
    cache_entry.keys = keys
    cache_entry.values = values
    cache_entry.offset = int(keys.shape[2])


def model_identity(loaded: LoadedModel) -> dict[str, Any]:
    args = loaded.model.args
    return {
        "model_id": loaded.model_id,
        "num_layers": args.num_hidden_layers,
        "hidden_size": args.hidden_size,
        "num_attention_heads": args.num_attention_heads,
        "num_key_value_heads": args.num_key_value_heads,
        "head_dim": args.head_dim,
        "rope_theta": args.rope_theta,
    }


def validate_pair(source: LoadedModel, target: LoadedModel) -> None:
    """Fail early unless loaded MLX configs match the expected Qwen3 pair."""
    expected = (
        (source, (28, 2048, 16, 8, 128, 1_000_000.0)),
        (target, (36, 4096, 32, 8, 128, 1_000_000.0)),
    )
    fields = (
        "num_layers", "hidden_size", "num_attention_heads",
        "num_key_value_heads", "head_dim", "rope_theta",
    )
    for loaded, values in expected:
        actual = model_identity(loaded)
        for field, value in zip(fields, values):
            if actual[field] != value:
                raise RuntimeError(
                    f"{loaded.model_id}: {field}={actual[field]!r}, expected {value!r}"
                )
    source_vocab = len(source.tokenizer)
    target_vocab = len(target.tokenizer)
    if source_vocab != target_vocab:
        raise RuntimeError(f"tokenizer vocab size mismatch: {source_vocab} != {target_vocab}")
    source_hf_tokenizer = getattr(source.tokenizer, "_tokenizer", source.tokenizer)
    target_hf_tokenizer = getattr(target.tokenizer, "_tokenizer", target.tokenizer)
    if getattr(source_hf_tokenizer, "special_tokens_map", None) != getattr(
        target_hf_tokenizer, "special_tokens_map", None
    ):
        raise RuntimeError("tokenizer special-token maps differ")
    for name in ("bos_token_id", "eos_token_id", "unk_token_id", "pad_token_id"):
        source_id = getattr(source_hf_tokenizer, name, None)
        target_id = getattr(target_hf_tokenizer, name, None)
        if source_id != target_id:
            raise RuntimeError(f"tokenizer {name} mismatch: {source_id} != {target_id}")


def environment_report() -> dict[str, Any]:
    from importlib.metadata import version
    import platform

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "mlx": version("mlx"),
        "mlx_lm": version("mlx-lm"),
        "transformers": version("transformers"),
        "default_device": str(mx.default_device()),
    }
