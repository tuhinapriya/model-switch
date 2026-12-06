"""Select source layers and fit MLX KV projection maps from a corpus JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from mlx_calibrate import calibrate_pair, save_calibrations, select_topk_source_layers
from mlx_runtime import (
    SOURCE_MLX_MODEL,
    SOURCE_MLX_REVISION,
    TARGET_MLX_MODEL,
    TARGET_MLX_REVISION,
    load_model,
    validate_pair,
)


def encode(tokenizer, text: str, max_tokens: int) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    token_ids = tokenizer.encode(rendered)
    return token_ids[:max_tokens]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, help="JSON object with train and validation text arrays")
    parser.add_argument("--output", default="artifacts/mac_kv_maps.safetensors")
    parser.add_argument("--report", default="artifacts/mac_calibration_report.json")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--selection-train-limit", type=int, default=8)
    parser.add_argument("--selection-validation-limit", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--l2-reg", type=float, default=1e-4)
    args = parser.parse_args()

    corpus_bytes = Path(args.corpus).read_bytes()
    corpus = json.loads(corpus_bytes)
    if not corpus.get("train") or not corpus.get("validation"):
        raise ValueError("corpus must have non-empty train and validation arrays")
    source = load_model(SOURCE_MLX_MODEL)
    target = load_model(TARGET_MLX_MODEL)
    validate_pair(source, target)

    train_ids = [encode(source.tokenizer, text, args.max_tokens) for text in corpus["train"]]
    validation_ids = [encode(source.tokenizer, text, args.max_tokens) for text in corpus["validation"]]
    selection_train = train_ids[:args.selection_train_limit]
    selection_validation = validation_ids[:args.selection_validation_limit]
    selected_layers, selection_reports = [], []
    for target_layer in range(len(target.model.layers)):
        selected, ranked = select_topk_source_layers(
            source.model,
            target.model,
            selection_train,
            selection_validation,
            target_layer,
            k=args.top_k,
            l2_reg=args.l2_reg,
        )
        selected_layers.append(selected)
        selection_reports.append({"target_layer": target_layer, "selected": selected, "ranked": ranked})

    calibrations, validation_report = calibrate_pair(
        source.model,
        target.model,
        train_ids,
        validation_ids,
        selected_layers,
        l2_reg=args.l2_reg,
    )
    metadata = {
        "source_model_id": SOURCE_MLX_MODEL,
        "source_model_revision": SOURCE_MLX_REVISION,
        "target_model_id": TARGET_MLX_MODEL,
        "target_model_revision": TARGET_MLX_REVISION,
        "source_artifact_precision": "4-bit MLX weights",
        "mapper_deployment_dtype": "bfloat16",
        "top_k": args.top_k,
        "l2_reg": args.l2_reg,
        "feature_order": "selected-layer-major, then KV-head-major, then head-dimension",
        "calibration_corpus_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
        "train_sequence_count": len(train_ids),
        "validation_sequence_count": len(validation_ids),
        "max_tokens_per_sequence": args.max_tokens,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    save_calibrations(args.output, calibrations, metadata)
    Path(args.report).write_text(json.dumps({
        "metadata": metadata,
        "selection": selection_reports,
        "validation": validation_report,
    }, indent=2) + "\n")
    print(f"saved mapper artifact: {args.output}")
    print(f"saved held-out calibration report: {args.report}")


if __name__ == "__main__":
    main()
