"""Local FastAPI/SSE dashboard for comparing Mac escalation branches."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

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


ROOT = Path(__file__).resolve().parents[1]
UI_PATH = ROOT / "ui" / "index.html"
TASKS_PATH = Path(os.environ.get("KV_EVAL_TASKS", ROOT / "data" / "eval_tasks.json"))
MAPPING_PATH = Path(os.environ.get("KV_MAPPINGS_PATH", ROOT / "artifacts" / "mac_kv_maps_calibrated_k4.safetensors"))
MAPPING_REPORT_PATH = Path(os.environ.get("KV_MAPPING_REPORT", ROOT / "artifacts" / "mac_calibration_calibrated_k4.json"))
RUN_HISTORY_PATH = Path(os.environ.get("KV_RUN_HISTORY", ROOT / "artifacts" / "mac_dashboard_runs.jsonl"))


class RunRequest(BaseModel):
    task_id: str | None = None
    prompt: str | None = None
    context_tokens: int = Field(default=2048, ge=512, le=8192)
    source_prefix_tokens: int = Field(default=32, ge=0, le=256)
    continuation_tokens: int = Field(default=96, ge=1, le=512)
    suffix_repair: int = Field(default=32, ge=0, le=128)
    repeats: int = Field(default=1, ge=1, le=10)


@dataclass
class RunSession:
    run_id: str
    loop: asyncio.AbstractEventLoop
    events: list[dict] = field(default_factory=list)
    wake_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    lock: threading.Lock = field(default_factory=threading.Lock)
    done: bool = False

    def emit(self, payload: dict) -> None:
        event = {"run_id": self.run_id, "time": datetime.now(timezone.utc).isoformat(), **payload}
        with self.lock:
            self.events.append(event)
        self.loop.call_soon_threadsafe(self.wake_queue.put_nowait, None)

    def finish(self) -> None:
        with self.lock:
            self.done = True
        self.loop.call_soon_threadsafe(self.wake_queue.put_nowait, None)


class DashboardState:
    def __init__(self):
        self.guard = threading.Lock()
        self.active = False
        self.sessions: dict[str, RunSession] = {}
        self.models: tuple[Any, Any] | None = None
        self.mappings = None
        self.mapping_metadata: dict | None = None
        self.backend_lock = threading.Lock()

    def mapping_status(self) -> dict:
        if not MAPPING_PATH.exists():
            return {"available": False, "label": "Mapper missing", "warning": "Run calibration first."}
        report = {}
        if MAPPING_REPORT_PATH.exists():
            try:
                report = json.loads(MAPPING_REPORT_PATH.read_text())
            except (OSError, json.JSONDecodeError):
                report = {}
        metadata = report.get("metadata", {})
        train_count = metadata.get("train_sequence_count", 0)
        validation_count = metadata.get("validation_sequence_count", 0)
        bad_r2 = False
        for layer in report.get("validation", []):
            for kind in ("key", "value"):
                r2 = layer.get(kind, {}).get("bfloat16", {}).get("r2")
                if r2 is not None and r2 < 0:
                    bad_r2 = True
        generation = report.get("generation_validation", {})
        generation_passed = bool(generation.get("passed"))
        projection_passed = bool(metadata.get("projection_validation_passed"))
        smoke = train_count < 300 or validation_count < 32 or bad_r2 or not generation_passed or not projection_passed
        return {
            "available": True,
            "label": "Projection not validated" if smoke else "Projection checks passed",
            "smoke": smoke,
            "train_sequences": train_count,
            "validation_sequences": validation_count,
            "negative_validation_r2": bad_r2,
            "generation_validation": generation,
            "projection_validation_passed": projection_passed,
            "path": str(MAPPING_PATH.relative_to(ROOT)) if MAPPING_PATH.is_relative_to(ROOT) else str(MAPPING_PATH),
            "warning": "" if not smoke else "KV projection checks have not passed.",
        }

    def load_backend(self, emit) -> tuple[Any, Any, list, dict]:
        with self.backend_lock:
            if self.models is None:
                emit({"event": "backend_loading", "message": "Loading pinned 4-bit models into MLX memory…"})
                source = load_model(SOURCE_MLX_MODEL)
                target = load_model(TARGET_MLX_MODEL)
                validate_pair(source, target)
                self.models = source, target
            if self.mappings is None:
                if not MAPPING_PATH.exists():
                    raise FileNotFoundError(f"mapper artifact not found: {MAPPING_PATH}")
                calibrations, metadata = load_calibrations(MAPPING_PATH)
                if metadata.get("mapper_format_version") != 2:
                    raise ValueError("mapper artifact predates held-out projection validation; recalibrate before using it")
                expected = {
                    "source_model_id": SOURCE_MLX_MODEL,
                    "source_model_revision": SOURCE_MLX_REVISION,
                    "target_model_id": TARGET_MLX_MODEL,
                    "target_model_revision": TARGET_MLX_REVISION,
                }
                for key, value in expected.items():
                    if metadata.get(key) != value:
                        raise ValueError(f"mapper {key} does not match the loaded model revision")
                self.mappings = [item.as_projection() for item in calibrations]
                self.mapping_metadata = metadata
            return self.models[0], self.models[1], self.mappings, self.mapping_metadata


state = DashboardState()
app = FastAPI(title="Adaptive KV Handoff Demo", docs_url=None, redoc_url=None)


def _tasks() -> list[dict]:
    try:
        return json.loads(TASKS_PATH.read_text()).get("tasks", [])
    except (OSError, json.JSONDecodeError):
        return []


def _build_prompt(tokenizer, content: str, context_tokens: int) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    query_ids = tokenizer.encode(rendered)
    if len(query_ids) >= context_tokens:
        raise ValueError(f"Prompt is already {len(query_ids)} tokens; reduce it or raise context length.")
    filler_ids = tokenizer.encode(
        "Background record: lease ownership expires. Committed records are ordered by fencing token. "
    )
    fill_count = context_tokens - len(query_ids)
    return (filler_ids * ((fill_count + len(filler_ids) - 1) // len(filler_ids)))[:fill_count] + query_ids


def _decorate_result(result: dict, task: dict | None, tokenizer) -> dict:
    scores: dict[str, list[float]] = {}
    for strategy, summary in result["strategies"].items():
        decorated = []
        run_scores = []
        for run in summary["runs"]:
            ids = run["generated_token_ids"]
            prefix_count = run["source_output_prefix_tokens"]
            answer = tokenizer.decode(ids)
            if strategy == "small_only":
                source_text, target_text = answer, ""
            elif strategy == "large_only":
                source_text, target_text = "", answer
            else:
                source_text = tokenizer.decode(ids[:prefix_count])
                target_text = tokenizer.decode(ids[prefix_count:])
            grade = grade_answer(task, answer) if task else None
            if grade is not None:
                run_scores.append(float(grade["passed"]))
            decorated.append({
                **run,
                "answer": answer,
                "source_text": source_text,
                "target_text": target_text,
                "grade": grade,
            })
        if run_scores:
            scores[strategy] = run_scores
        result["strategies"][strategy]["runs"] = decorated
        result["strategies"][strategy]["task_score"] = (
            sum(run_scores) / len(run_scores) if run_scores else None
        )
    if task:
        result["aggregate_task_scores"] = {
            name: sum(values) / len(values) for name, values in scores.items()
        }
        aggregate = result["aggregate_task_scores"]
        result["capability_gap_recovery"] = capability_gap_recovery(
            aggregate["small_only"], aggregate["large_only"], aggregate["projected_escalation"]
        )
        result["stateless_vs_projected_task_score_delta"] = (
            aggregate["projected_escalation"] - aggregate["stateless_escalation"]
        )
    stateless = result["strategies"]["stateless_escalation"]["median_handoff_to_first_token_seconds"]
    projected = result["strategies"]["projected_escalation"]["median_handoff_to_first_token_seconds"]
    result["median_handoff_speedup"] = handoff_speedup(stateless, projected) if projected > 0 else None
    return result


def _append_history(result: dict) -> None:
    RUN_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RUN_HISTORY_PATH.open("a") as output:
        output.write(json.dumps(result, ensure_ascii=False) + "\n")


def _run_sync(session: RunSession, request: RunRequest, prompt: str, task: dict | None) -> dict:
    session.emit({"event": "run_started", "context_tokens": request.context_tokens, "task_id": request.task_id})
    source, target, mappings, mapping_metadata = state.load_backend(session.emit)
    prompt_ids = _build_prompt(source.tokenizer, prompt, request.context_tokens)
    session.emit({"event": "backend_ready", "message": "Models and mapper are ready; running branches sequentially."})

    def progress(event: dict) -> None:
        if event.get("event") == "branch_complete":
            ids = event["generated_token_ids"]
            prefix_count = event.get("source_output_prefix_tokens", 0)
            strategy = event["strategy"]
            event["answer"] = source.tokenizer.decode(ids)
            if strategy == "small_only":
                event["source_text"], event["target_text"] = event["answer"], ""
            elif strategy == "large_only":
                event["source_text"], event["target_text"] = "", event["answer"]
            else:
                event["source_text"] = source.tokenizer.decode(ids[:prefix_count])
                event["target_text"] = source.tokenizer.decode(ids[prefix_count:])
            if task:
                event["grade"] = grade_answer(task, event["answer"])
        session.emit(event)

    result = run_four_strategies(
        source.model,
        target.model,
        prompt_ids,
        source_prefix_tokens=request.source_prefix_tokens,
        continuation_tokens=request.continuation_tokens,
        mappings=mappings,
        suffix_length=request.suffix_repair,
        stop_id=source.tokenizer.eos_token_id,
        repeats=request.repeats,
        progress_callback=progress,
    )
    result["runtime_info"] = environment_report()
    result["run_id"] = session.run_id
    result["created_at"] = datetime.now(timezone.utc).isoformat()
    result["task"] = {"id": request.task_id, "prompt": prompt, "category": task.get("category") if task else "custom"}
    result["context_tokens"] = request.context_tokens
    result["source_prefix_tokens_requested"] = request.source_prefix_tokens
    result["continuation_tokens_requested"] = request.continuation_tokens
    result["suffix_repair"] = request.suffix_repair
    result["mapping_metadata"] = mapping_metadata
    result = _decorate_result(result, task, source.tokenizer)
    _append_history(result)
    session.emit({"event": "run_complete", "result": result})
    return result


async def _run_worker(session: RunSession, request: RunRequest, prompt: str, task: dict | None) -> None:
    try:
        await asyncio.to_thread(_run_sync, session, request, prompt, task)
    except Exception as error:
        session.emit({"event": "run_error", "message": f"{type(error).__name__}: {error}"})
    finally:
        session.finish()
        with state.guard:
            state.active = False


@app.get("/", response_class=HTMLResponse)
async def index():
    if not UI_PATH.exists():
        raise HTTPException(404, "ui/index.html is missing")
    return UI_PATH.read_text()


@app.get("/api/config")
async def config():
    return {
        "runtime": environment_report(),
        "source_model": SOURCE_MLX_MODEL,
        "target_model": TARGET_MLX_MODEL,
        "mapping": state.mapping_status(),
        "tasks": [{"id": task["id"], "category": task["category"], "prompt": task["prompt"]} for task in _tasks()],
        "busy": state.active,
    }


@app.post("/api/runs")
async def start_run(request: RunRequest):
    task = None
    prompt = (request.prompt or "").strip()
    if request.task_id:
        task = next((item for item in _tasks() if item["id"] == request.task_id), None)
        if task is None:
            raise HTTPException(404, "Unknown task id")
        prompt = task["prompt"]
    if not prompt:
        raise HTTPException(400, "Choose a task or enter a prompt")
    if request.suffix_repair not in (0, 32, 128):
        raise HTTPException(400, "Suffix repair must be 0, 32, or 128")
    if not MAPPING_PATH.exists():
        raise HTTPException(409, "No mapper artifact is configured. Fit mappings before starting a comparison.")
    with state.guard:
        if state.active:
            raise HTTPException(409, "The single-GPU demo is already running a task.")
        state.active = True
    loop = asyncio.get_running_loop()
    run_id = uuid4().hex
    session = RunSession(run_id, loop)
    state.sessions[run_id] = session
    session.emit({"event": "queued", "message": "Run queued on the Mac GPU."})
    asyncio.create_task(_run_worker(session, request, prompt, task))
    return {"run_id": run_id}


@app.get("/api/runs/{run_id}/events")
async def run_events(run_id: str):
    session = state.sessions.get(run_id)
    if session is None:
        raise HTTPException(404, "Run not found")

    async def stream():
        cursor = 0
        while True:
            with session.lock:
                pending = session.events[cursor:]
                done = session.done
            for event in pending:
                cursor += 1
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            if done and cursor >= len(session.events):
                break
            try:
                await asyncio.wait_for(session.wake_queue.get(), timeout=15)
            except asyncio.TimeoutError:
                yield ": keep-alive\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    })


@app.get("/api/history")
async def history(limit: int = 10):
    if not RUN_HISTORY_PATH.exists():
        return {"runs": []}
    lines = RUN_HISTORY_PATH.read_text().splitlines()[-max(1, min(limit, 50)):]
    runs = []
    for line in lines:
        try:
            runs.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return {"runs": runs}
