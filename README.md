# KV Handoff Lab

KV Handoff Lab is a local demo for comparing four ways to answer the same prompt with a smaller and a larger language model. It measures the time to the first answer token, total run time, and task scores, and shows each strategy's output.

## The four comparisons

1. **Small model** — the 1.7B model reads the prompt and generates the answer.
2. **Large model** — the 8B model reads the prompt and generates the answer.
3. **Small → large, full reread** — the small model drafts an opening; the large model reads the full context again and continues.
4. **Small → large, cache transfer** — the small model drafts an opening; its projected KV cache is transferred so the large model can continue. A short suffix is recomputed by the large model to repair the handoff.

The dashboard provides a prompt box, a **Run comparison** button, and an 8K-context demo. During a run, **Progress** shows which model is active and what it is doing. The four strategies run sequentially.

## Current implementation and results

- The current runtime uses Apple Silicon with MLX and the pinned 4-bit Qwen3 1.7B and 8B model artifacts. The model revisions and runtime configuration are in `src/mlx_runtime.py`.
- Calibration produces BF16 KV projection maps. The model weights are 4-bit; the KV cache itself is BF16.
- A 500-sequence, 1,024-token FineWeb-Edu calibration passed the held-out next-token gate on 64 sequences: projected/native agreement was **79.7%**, compared with **64.1%** for the small-model baseline; mean logit cosine was **0.954**.
- A live 2K easy-arithmetic run returned `42` for all four strategies. The harder concurrency prompt has not yet passed its task rubric, and an 8K task-quality evaluation is still outstanding. The next-token calibration result should not be read as proof of general task accuracy.
- The RoPE helper matches MLX Qwen3's split-half rotation. See `MAC_BUILD_STATUS.md` for calibration details, measured runs, and remaining limitations.
- The dashboard and inference path are currently MLX-based. The optional CUDA dependencies do not constitute an implemented NVIDIA runtime or a CUDA performance result.

## Setup

Use an Apple Silicon Mac with Python 3.11–3.13. Model files are downloaded from Hugging Face on first use. The calibration corpus and mapper are generated locally and are not stored in Git; allow time and disk space for those downloads and calibration.

```bash
git clone https://github.com/tuhinapriya/model-switch.git
cd model-switch
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[mac,mac-calibration]'
```

## Prepare the mapper

The dashboard requires the calibrated mapper and its validation report. From the repository root, generate them with:

```bash
python src/mac_prepare_calibration_corpus.py
python src/mac_calibrate.py \
  --corpus artifacts/mac_fineweb_edu_calibration.json \
  --output artifacts/mac_kv_maps_calibrated_k4.safetensors \
  --report artifacts/mac_calibration_calibrated_k4.json \
  --top-k 4 \
  --l2-reg 0.01
```

This is a substantial offline calibration, not a quick dashboard startup. The script prints layer and sequence progress. It writes generated files under `artifacts/`, which is ignored by Git. The dashboard checks the mapper's model revisions and validation gate before using it.

## Run the dashboard

From the repository root, after mapper preparation:

```bash
uvicorn mac_dashboard:app --app-dir src --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Stop the server with `Ctrl+C`.

The normal comparison uses a 2K context. **Run demo** uses a fixed concurrency prompt and an 8K context. The server listens on localhost only.

## Repository guide

- `ui/index.html` — dashboard UI and live progress display.
- `src/mac_dashboard.py` — local FastAPI server and comparison API.
- `src/mlx_engine.py` — token ledger, decoding, and handoff strategies.
- `src/mlx_projection.py` — RoPE-aware KV projection.
- `src/mac_prepare_calibration_corpus.py`, `src/mac_calibrate.py` — corpus preparation and mapper calibration.
- `src/mac_evaluate.py`, `data/eval_tasks.json` — task evaluation and grading.
- `impl_plan.md` — Mac-first implementation and future portability plan.
- `MAC_BUILD_STATUS.md` — detailed build and validation record.

## Research status

This is an experimental prototype. Results depend on model revisions, quantization, runtime, prompts, and context length. The current Mac measurements do not predict NVIDIA performance. See `AGENT_SPEC.md` for the original experiment specification.
