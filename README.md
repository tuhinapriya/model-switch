# Dynamic Inference Compute — Mid-Generation Model Switching

**Demo:** KV Handoff Lab

**Project question:** Can a small language model start an answer and pass its internal attention state to a larger model, so the larger model can continue with less delay while preserving answer quality?

This project measures that handoff against three alternatives. It includes a local dashboard for running the same prompt through all four approaches and comparing their outputs, answer scores, and timings.

## The four approaches

| Approach | What happens |
|---|---|
| **Small model** | Qwen3 1.7B reads the prompt and writes the full answer. |
| **Large model** | Qwen3 8B reads the prompt and writes the full answer. |
| **Small → large, full reread** | The 1.7B model drafts the opening. The 8B model then reads the full prompt and draft before continuing. |
| **Small → large, cache transfer** | The 1.7B model drafts the opening. Its KV cache is projected into the 8B model's format; the 8B model recomputes a short ending of that prefix, then continues. |

The dashboard runs these approaches one at a time. During a run, **Progress** identifies the active model and explains what it is doing. The results show each answer and a timing chart.

## What is a KV cache?

While generating text, a transformer stores per-layer **keys** and **values** for tokens it has already processed. This stored attention state is called the KV cache. Reusing it can avoid making a larger model process the entire prompt again.

The 1.7B and 8B models have different internal representations, so their caches cannot be copied directly. This project learns ridge-regression maps from paired model activations, converts the small model's cache to the large model's format, and recomputes a recent token suffix with the large model to repair part of the transfer. The model weights remain unchanged.

```text
Prompt ──┬── 1.7B writes full answer
         ├── 8B writes full answer
         ├── 1.7B drafts ── 8B rereads prompt and draft ── continues
         └── 1.7B drafts ── project KV cache ── 8B repairs suffix ── continues
```

## Current implementation

- Runtime used for the validated prototype: MLX. The reported results below are from this implementation; do not attribute them to a Jetson run.
- Models: pinned 4-bit Qwen3 1.7B and 8B artifacts. Model revisions are recorded in [`src/mlx_runtime.py`](src/mlx_runtime.py).
- Cache: BF16. The cache is not 4-bit just because the model weights are 4-bit.
- Handoff: full-head K/V ridge maps, `k=4`, BF16 mapper weights, and a 32-token suffix repair by default.
- Trigger: fixed source prefix (32 generated tokens by default). There is no confidence-based or adaptive model switch yet.
- **Jetson target:** NVIDIA Jetson is the intended edge deployment target. A CUDA/Jetson runtime adapter and Jetson validation are still future work; no Jetson measurements are available.

## Validation so far

- **Held-out cache-transfer check:** trained on 500 FineWeb-Edu sequences of 1,024 tokens and checked on 64 separate sequences. Projected-to-native 8B next-token agreement was **79.7% (51/64)**; the 1.7B-to-native 8B baseline was **64.1% (41/64)**. Mean logit cosine was **0.954**.
- **Easy task:** in one 2K-context dashboard run, all four approaches answered `42` correctly. Projected handoff reached the first target token 5.49× sooner than full reread in that single run; this is an example measurement, not a repeated benchmark.
- **Known gaps:** a live concurrency task did not pass its answer rubric. Task quality at 8K context and repeated, warmed timing comparisons are not yet established. An 8K cache-length smoke check is not an 8K semantic-quality result.

The held-out next-token check is a useful projection diagnostic. It does not establish that the handoff will preserve quality on every task. See [`MAC_BUILD_STATUS.md`](MAC_BUILD_STATUS.md) for the run details and remaining work.

## Setup

The runnable prototype uses MLX and Python 3.11–3.13. These commands set up that implementation; they do not set up a Jetson deployment. Model files are downloaded from Hugging Face on first use. Calibration downloads a FineWeb-Edu sample and takes substantial time. Generated datasets, mapper files, reports, and run history are stored locally under `artifacts/`, which is excluded from Git.

```bash
git clone https://github.com/tuhinapriya/model-switch.git
cd model-switch
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[mac,mac-calibration]'
```

## Calibrate the cache mapper

The dashboard needs a validated mapper and its report. Generate both from the repository root:

```bash
python src/mac_prepare_calibration_corpus.py
python src/mac_calibrate.py \
  --corpus artifacts/mac_fineweb_edu_calibration.json \
  --output artifacts/mac_kv_maps_calibrated_k4.safetensors \
  --report artifacts/mac_calibration_calibrated_k4.json \
  --top-k 4 \
  --l2-reg 0.01
```

The calibration command prints layer and sequence progress. The dashboard checks the model revisions and validation gate before it uses the mapper.

## Start the dashboard

After calibration, run:

```bash
python -m uvicorn mac_dashboard:app --app-dir src --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The server listens on localhost; stop it with `Ctrl+C`.

- **Run comparison** uses a 2K-token context.
- **Run demo** uses a fixed concurrency prompt and an 8K-token context.

## Code map

| File | Purpose |
|---|---|
| [`ui/index.html`](ui/index.html) | Dashboard and live progress display |
| [`src/mac_dashboard.py`](src/mac_dashboard.py) | Local web server and comparison API |
| [`src/mlx_engine.py`](src/mlx_engine.py) | Token ledger, decoding, and handoff strategies |
| [`src/mlx_projection.py`](src/mlx_projection.py) | RoPE-aware KV projection |
| [`src/mac_prepare_calibration_corpus.py`](src/mac_prepare_calibration_corpus.py) | Calibration corpus preparation |
| [`src/mac_calibrate.py`](src/mac_calibrate.py) | Mapper fitting and validation |
| [`src/mac_evaluate.py`](src/mac_evaluate.py), [`data/eval_tasks.json`](data/eval_tasks.json) | Task evaluation and grading |
| [`impl_plan.md`](impl_plan.md) | Implementation plan and portability work |
| [`AGENT_SPEC.md`](AGENT_SPEC.md) | Original experiment specification |
