"""Run the curated task set through the four MLX strategies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mlx_calibrate import load_calibrations
from mlx_eval_harness import capability_gap_recovery, handoff_speedup, run_four_strategies
from mlx_runtime import (
    SOURCE_MLX_MODEL,
    SOURCE_MLX_REVISION,
    TARGET_MLX_MODEL,
    TARGET_MLX_REVISION,
    environment_report,
    load_model,
    validate_pair,
)
from task_grader import grade_answer


def _encode_chat(tokenizer, content: str, context_tokens: int = 0) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    query_ids = tokenizer.encode(rendered)
    if context_tokens <= 0:
        return query_ids
    if len(query_ids) >= context_tokens:
        raise ValueError(f"task prompt has {len(query_ids)} tokens, not below context limit {context_tokens}")
    filler = tokenizer.encode(
        "Background record: lease ownership is time limited. Committed records are ordered by fencing token. "
    )
    fill_count = context_tokens - len(query_ids)
    padded = (filler * ((fill_count + len(filler) - 1) // len(filler)))[:fill_count]
    return padded + query_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mappings", required=True, help="MLX safetensors mapper artifact")
    parser.add_argument("--tasks", default="data/eval_tasks.json")
    parser.add_argument("--context-tokens", type=int, default=8192)
    parser.add_argument("--source-prefix-tokens", type=int, default=32)
    parser.add_argument("--continuation-tokens", type=int, default=96)
    parser.add_argument("--suffix-repair", type=int, choices=(0, 32, 128), default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--task-ids", nargs="*", help="optional task id subset for a focused smoke run")
    parser.add_argument("--output", default="mac_eval_results.json")
    args = parser.parse_args()

    source = load_model(SOURCE_MLX_MODEL)
    target = load_model(TARGET_MLX_MODEL)
    validate_pair(source, target)
    calibrations, mapping_metadata = load_calibrations(args.mappings)
    expected_mapping_ids = {
        "source_model_id": SOURCE_MLX_MODEL,
        "source_model_revision": SOURCE_MLX_REVISION,
        "target_model_id": TARGET_MLX_MODEL,
        "target_model_revision": TARGET_MLX_REVISION,
    }
    for key, expected in expected_mapping_ids.items():
        if mapping_metadata.get(key) != expected:
            raise ValueError(f"mapper artifact {key}={mapping_metadata.get(key)!r}, expected {expected!r}")
    mappings = [calibration.as_projection() for calibration in calibrations]
    task_data = json.loads(Path(args.tasks).read_text())
    if args.task_ids:
        task_data["tasks"] = [task for task in task_data["tasks"] if task["id"] in args.task_ids]
    if not task_data["tasks"]:
        raise ValueError("no evaluation tasks selected")
    task_results = []

    for task in task_data["tasks"]:
        prompt_ids = _encode_chat(source.tokenizer, task["prompt"], args.context_tokens)
        result = run_four_strategies(
            source.model,
            target.model,
            prompt_ids,
            source_prefix_tokens=args.source_prefix_tokens,
            continuation_tokens=args.continuation_tokens,
            mappings=mappings,
            suffix_length=args.suffix_repair,
            stop_id=source.tokenizer.eos_token_id,
            repeats=args.repeats,
        )
        scored = {}
        for strategy, summary in result["strategies"].items():
            runs = []
            for run in summary["runs"]:
                answer = source.tokenizer.decode(run["generated_token_ids"])
                grade = grade_answer(task, answer)
                runs.append({**run, "answer": answer, "grade": grade})
            score = sum(run["grade"]["passed"] for run in runs) / len(runs)
            scored[strategy] = {**summary, "task_score": score, "runs": runs}
        task_results.append({"task_id": task["id"], "category": task["category"], "strategies": scored})

    aggregate = {}
    for strategy in ("small_only", "large_only", "stateless_escalation", "projected_escalation"):
        values = [item["strategies"][strategy]["task_score"] for item in task_results]
        aggregate[strategy] = sum(values) / len(values) if values else None
    result = {
        "runtime": environment_report(),
        "model_artifacts": [SOURCE_MLX_MODEL, TARGET_MLX_MODEL],
        "mapping_metadata": mapping_metadata,
        "context_tokens": args.context_tokens,
        "suffix_repair": args.suffix_repair,
        "aggregate_task_scores": aggregate,
        "capability_gap_recovery": capability_gap_recovery(
            aggregate["small_only"], aggregate["large_only"], aggregate["projected_escalation"]
        ),
        "stateless_vs_projected_task_score_delta": aggregate["projected_escalation"] - aggregate["stateless_escalation"],
        "tasks": task_results,
    }
    stateless_times = [
        run["handoff_to_first_token_seconds"]
        for task in task_results
        for run in task["strategies"]["stateless_escalation"]["runs"]
    ]
    projected_times = [
        run["handoff_to_first_token_seconds"]
        for task in task_results
        for run in task["strategies"]["projected_escalation"]["runs"]
    ]
    if stateless_times and projected_times:
        result["median_handoff_speedup"] = handoff_speedup(
            sorted(stateless_times)[len(stateless_times) // 2],
            sorted(projected_times)[len(projected_times) // 2],
        )
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: result[key] for key in (
        "runtime", "aggregate_task_scores", "capability_gap_recovery", "median_handoff_speedup"
    ) if key in result}, indent=2))


if __name__ == "__main__":
    main()
