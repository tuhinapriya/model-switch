"""Select source layers and fit MLX KV projection maps from a corpus JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from mlx_calibrate import (
    calibrate_pair,
    save_calibrations,
    select_topk_source_layers,
    validate_next_token_agreement,
)
from mlx_runtime import (
    SOURCE_MLX_MODEL,
    SOURCE_MLX_REVISION,
    TARGET_MLX_MODEL,
    TARGET_MLX_REVISION,
    load_model,
    validate_pair,
)


def encode(tokenizer, text: str, max_tokens: int) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)[:max_tokens]


def _read_sequences(corpus: dict, split: str, tokenizer, max_tokens: int) -> list[list[int]]:
    token_splits = corpus.get("token_ids", {})
    if split in token_splits:
        sequences = token_splits[split]
        if not isinstance(sequences, list) or any(not isinstance(row, list) for row in sequences):
            raise ValueError(f"token_ids.{split} must be a list of token-id lists")
        return [[int(token) for token in row[:max_tokens]] for row in sequences]
    texts = corpus.get(split, [])
    return [encode(tokenizer, text, max_tokens) for text in texts]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, help="JSON object with train and validation text arrays")
    parser.add_argument("--output", default="artifacts/mac_kv_maps.safetensors")
    parser.add_argument("--report", default="artifacts/mac_calibration_report.json")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--selection-tokens", type=int, default=256)
    parser.add_argument("--selection-train-limit", type=int, default=24)
    parser.add_argument("--selection-validation-limit", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=4, help="k=4 is the Mac memory-safe starting point; exact-pair reference selected k=10 on a large GPU")
    parser.add_argument("--l2-reg", type=float, default=0.01)
    args = parser.parse_args()

    corpus_bytes = Path(args.corpus).read_bytes()
    corpus = json.loads(corpus_bytes)
    if not (corpus.get("token_ids", {}).get("train") or corpus.get("train")) or not (
        corpus.get("token_ids", {}).get("validation") or corpus.get("validation")
    ):
        raise ValueError("corpus must have non-empty train and validation arrays")
    source = load_model(SOURCE_MLX_MODEL)
    target = load_model(TARGET_MLX_MODEL)
    validate_pair(source, target)

    train_ids = _read_sequences(corpus, "train", source.tokenizer, args.max_tokens)
    validation_ids = _read_sequences(corpus, "validation", source.tokenizer, args.max_tokens)
    selection_train = _read_sequences(corpus, "selection_train", source.tokenizer, args.selection_tokens)
    selection_validation = _read_sequences(corpus, "selection_validation", source.tokenizer, args.selection_tokens)
    if not selection_train:
        selection_train = [row[:args.selection_tokens] for row in train_ids[:args.selection_train_limit]]
    if not selection_validation:
        selection_validation = [row[:args.selection_tokens] for row in validation_ids[:args.selection_validation_limit]]
    if len(train_ids) < 300 or len(validation_ids) < 32:
        raise ValueError("quality calibration requires at least 300 training and 32 held-out sequences; use the FineWeb-Edu corpus preparation script")
    selected_layers, selection_reports = [], []
    for target_layer in range(len(target.model.layers)):
        print(f"Selecting source layers for target layer {target_layer + 1}/{len(target.model.layers)}", flush=True)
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
    generation_validation = validate_next_token_agreement(
        source.model,
        target.model,
        validation_ids,
        calibrations,
    )
    has_negative_r2 = any(
        layer[kind]["bfloat16"]["r2"] is not None and layer[kind]["bfloat16"]["r2"] < 0
        for layer in validation_report
        for kind in ("key", "value")
    )
    projection_validation_passed = (
        generation_validation["passed"]
        and len(train_ids) >= 300
        and len(validation_ids) >= 32
        and not has_negative_r2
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
        "feature_order": "selected-layer-major, then KV-head-major, then head-dimension; multi-output ridge is columnwise equivalent to independent target-head maps",
        "calibration_corpus_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
        "calibration_corpus": corpus.get("metadata", {}).get("dataset", "local corpus"),
        "train_sequence_count": len(train_ids),
        "validation_sequence_count": len(validation_ids),
        "max_tokens_per_sequence": args.max_tokens,
        "mapper_format_version": 2,
        "generation_validation_passed": generation_validation["passed"],
        "projection_validation_passed": projection_validation_passed,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    save_calibrations(args.output, calibrations, metadata)
    Path(args.report).write_text(json.dumps({
        "metadata": metadata,
        "selection": selection_reports,
        "validation": validation_report,
        "generation_validation": generation_validation,
    }, indent=2) + "\n")
    print(f"saved mapper artifact: {args.output}")
    print(f"saved held-out calibration report: {args.report}")


if __name__ == "__main__":
    main()
