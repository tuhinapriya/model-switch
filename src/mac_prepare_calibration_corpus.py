"""Stream a reproducible FineWeb-Edu calibration split without downloading the corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

from mlx_runtime import SOURCE_MLX_MODEL, SOURCE_MLX_REVISION


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/mac_fineweb_edu_calibration.json")
    parser.add_argument("--sequence-length", type=int, default=1024)
    parser.add_argument("--train", type=int, default=500)
    parser.add_argument("--selection-train", type=int, default=24)
    parser.add_argument("--selection-validation", type=int, default=8)
    parser.add_argument("--validation", type=int, default=64)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--shuffle-buffer", type=int, default=10_000)
    args = parser.parse_args()
    if min(args.sequence_length, args.train, args.selection_train,
           args.selection_validation, args.validation) <= 0:
        raise ValueError("sequence and split sizes must be positive")

    tokenizer = AutoTokenizer.from_pretrained(
        SOURCE_MLX_MODEL,
        revision=SOURCE_MLX_REVISION,
        use_fast=True,
    )
    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        "default",
        split="train",
        streaming=True,
    ).shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)

    names = ("train", "selection_train", "selection_validation", "validation")
    counts = {
        "train": args.train,
        "selection_train": args.selection_train,
        "selection_validation": args.selection_validation,
        "validation": args.validation,
    }
    splits = {name: [] for name in names}
    target_count = sum(counts.values())
    for example in dataset:
        text = example.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < args.sequence_length:
            continue
        ids = [int(token) for token in ids[:args.sequence_length]]
        for name in names:
            if len(splits[name]) < counts[name]:
                splits[name].append(ids)
                break
        total = sum(len(rows) for rows in splits.values())
        if total >= target_count:
            break
        if total and total % 50 == 0 and all(len(splits[name]) >= counts[name] for name in names[:1]):
            print(f"collected {total}/{target_count} sequences", flush=True)

    if any(len(splits[name]) != counts[name] for name in names):
        obtained = {name: len(rows) for name, rows in splits.items()}
        raise RuntimeError(f"FineWeb-Edu stream ended before all splits were complete: {obtained}")

    metadata = {
        "dataset": "HuggingFaceFW/fineweb-edu:default/train",
        "tokenizer": SOURCE_MLX_MODEL,
        "tokenizer_revision": SOURCE_MLX_REVISION,
        "sequence_length": args.sequence_length,
        "seed": args.seed,
        "shuffle_buffer": args.shuffle_buffer,
        "splits": counts,
        "tokenization": "raw text, no chat template, no added special tokens",
    }
    document = {"token_ids": splits, "metadata": metadata}
    encoded = json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode()
    metadata["corpus_sha256"] = hashlib.sha256(encoded).hexdigest()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, ensure_ascii=False) + "\n")
    print(f"saved {output} ({len(encoded) / 1e6:.1f} MB)", flush=True)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
