from __future__ import annotations

from dataclasses import dataclass
import platform

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


SOURCE_MODEL = "Qwen/Qwen3-1.7B"
TARGET_MODEL = "Qwen/Qwen3-8B"
SOURCE_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
TARGET_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


@dataclass(frozen=True)
class ModelIdentity:
    model_id: str
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float


def resolve_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tokenizer(model_id: str, revision: str = "main"):
    return AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)


def load_model(
    model_id: str,
    *,
    revision: str = "main",
    device: torch.device | str | None = None,
    quantization: str | None = None,
):
    device = resolve_device(str(device) if device is not None else None)
    if quantization not in (None, "4bit", "8bit"):
        raise ValueError("quantization must be None, '4bit', or '8bit'")

    kwargs: dict = {
        "revision": revision,
        "trust_remote_code": False,
        "torch_dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
    }
    if quantization is not None:
        if device.type != "cuda":
            raise RuntimeError("4-bit/8-bit loading requires a CUDA NVIDIA backend")
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=quantization == "4bit",
            load_in_8bit=quantization == "8bit",
            bnb_4bit_compute_dtype=torch.bfloat16 if quantization == "4bit" else None,
            bnb_4bit_use_double_quant=True if quantization == "4bit" else False,
        )
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    if quantization is None:
        model.to(device)
    return model


def model_identity(model) -> ModelIdentity:
    c = model.config
    head_dim = getattr(c, "head_dim", c.hidden_size // c.num_attention_heads)
    return ModelIdentity(
        model_id=getattr(c, "_name_or_path", ""),
        num_layers=c.num_hidden_layers,
        hidden_size=c.hidden_size,
        num_attention_heads=c.num_attention_heads,
        num_key_value_heads=c.num_key_value_heads,
        head_dim=head_dim,
        rope_theta=float(c.rope_theta),
    )


def validate_qwen3_identity(model, expected: ModelIdentity) -> None:
    actual = model_identity(model)
    if actual.num_layers != expected.num_layers:
        raise RuntimeError(f"layer count mismatch: {actual.num_layers} != {expected.num_layers}")
    if actual.hidden_size != expected.hidden_size:
        raise RuntimeError(f"hidden size mismatch: {actual.hidden_size} != {expected.hidden_size}")
    if actual.num_attention_heads != expected.num_attention_heads:
        raise RuntimeError(f"query head mismatch: {actual.num_attention_heads} != {expected.num_attention_heads}")
    if actual.num_key_value_heads != expected.num_key_value_heads:
        raise RuntimeError(f"KV head mismatch: {actual.num_key_value_heads} != {expected.num_key_value_heads}")
    if actual.head_dim != expected.head_dim:
        raise RuntimeError(f"head dimension mismatch: {actual.head_dim} != {expected.head_dim}")
    if actual.rope_theta != expected.rope_theta:
        raise RuntimeError(f"RoPE theta mismatch: {actual.rope_theta} != {expected.rope_theta}")


def source_target_validation() -> tuple[ModelIdentity, ModelIdentity]:
    return (
        ModelIdentity(SOURCE_MODEL, 28, 2048, 16, 8, 128, 1_000_000.0),
        ModelIdentity(TARGET_MODEL, 36, 4096, 32, 8, 128, 1_000_000.0),
    )


def last_token_forward(model, input_ids: torch.Tensor, attention_mask=None, past_key_values=None):
    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
    cache = outputs.past_key_values
    return outputs.logits[:, -1, :], cache


def cache_tensors(cache: DynamicCache, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(cache, DynamicCache):
        raise TypeError(f"expected DynamicCache, got {type(cache).__name__}")
    if layer_idx >= len(cache.key_cache):
        raise IndexError(f"cache layer {layer_idx} out of range")
    return cache.key_cache[layer_idx], cache.value_cache[layer_idx]


def cache_length(cache: DynamicCache) -> int:
    if len(cache.key_cache) == 0:
        return 0
    return cache.key_cache[0].shape[-2]


def environment_report() -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "mps_available": torch.backends.mps.is_available(),
    }
