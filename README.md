# Faster 8B Continuations with 1.7B→8B KV Handoff

**Demo:** KV Handoff Lab

This prototype targets one outcome: reduce handoff latency when escalating from Qwen3 1.7B to Qwen3 8B mid-generation, without recomputing the full context. It transfers cache state between the model pair, then lets the 8B model continue generation.

The project compares four inference strategies:

| Strategy | Description |
|---|---|
| Small only | Qwen3 1.7B handles the prompt and generates the answer. |
| Large only | Qwen3 8B handles the prompt and generates the answer. |
| Full-reread handoff | The small model generates a prefix; the large model rereads the prompt and prefix before continuing. |
| Projected-cache handoff | The small model generates a prefix; its KV cache is projected into the larger model's representation, a short suffix is recomputed, and the larger model continues. |

```mermaid
flowchart LR
    A[Qwen3 1.7B\nPrompt + Prefix] --> B[1.7B KV cache]
    B --> C[Ridge + RoPE\nKV projection]
    C --> D[Qwen3 8B\nSuffix recompute]
    D --> E[8B continuation]
```

## How cache transfer works

Transformers store attention keys and values for processed tokens in a KV cache. A larger model cannot directly use another model's cache because its internal representations differ. This prototype learns ridge-regression mappings from paired model activations to project key and value states between this specific Qwen3 model pair. It also accounts for rotary position embeddings (RoPE) when mapping keys. After projection, the target model recomputes a short suffix to help align its cache before generating the continuation.

The handoff currently uses a fixed source prefix; adaptive confidence-based routing is not implemented. The models' weights are unchanged.

## Results and limitations

The prototype was developed and measured with MLX on Apple Silicon. **NVIDIA Jetson is a target for future deployment and evaluation; this repository does not yet report Jetson measurements.**

- **Held-out next-token agreement:** On 64 held-out sequences of up to 1,024 tokens, projected-cache predictions agreed with the native Qwen3 8B cache's top next token on 51/64 sequences (**79.7%**). The Qwen3 1.7B baseline agreed on 41/64 (**64.1%**). Mean logit cosine for the projected path was 0.954. This is a token-level diagnostic, not a task-quality score.
- **2K-context arithmetic run:** In one run, projected handoff reached the first 8B token in 1.14 seconds versus 6.25 seconds for full reread (**5.5× lower handoff latency**). Both returned the correct answer.
- **8K-context demo run:** In one run, projected handoff completed in 14.2 seconds versus 38.1 seconds for full reread (**2.7× lower end-to-end time**). The run was not graded for answer quality.

Timing figures are individual prototype measurements, not repeated benchmarks. Results are specific to the recorded hardware, runtime, model artifacts, prompts, and decoding configuration. Task quality at long context, repeated warmed timing, adaptive routing, and NVIDIA deployment remain open work.

## Run the dashboard

The current runtime uses Apple MLX and requires Apple Silicon. Python 3.11–3.13 is supported by the project configuration. Model files are downloaded from Hugging Face on first use. Calibration downloads a FineWeb-Edu sample and can take substantial time. Generated corpora, mapper weights, reports, and run history are stored in the ignored `artifacts/` directory.

```bash
git clone https://github.com/tuhinapriya/model-switch.git
cd model-switch
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[mac,mac-calibration]'
```

Prepare the calibration corpus and mapper:

```bash
python src/mac_prepare_calibration_corpus.py
python src/mac_calibrate.py \
  --corpus artifacts/mac_fineweb_edu_calibration.json \
  --output artifacts/mac_kv_maps_calibrated_k4.safetensors \
  --report artifacts/mac_calibration_calibrated_k4.json \
  --top-k 4 \
  --l2-reg 0.01
```

Start the local dashboard:

```bash
python -m uvicorn mac_dashboard:app --app-dir src --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000). The service binds to localhost. **Run comparison** uses a 2K context; **Run demo** uses an 8K synthetic context.

## Core files

- `src/mlx_engine.py`: token ledger, branch execution, and handoff strategies.
- `src/mlx_projection.py`: RoPE-aware KV projection.
- `src/mac_calibrate.py`: ridge mapper calibration and validation.
- `src/mac_evaluate.py`: four-strategy evaluation harness.
- `src/mac_dashboard.py` + `ui/index.html`: local dashboard API and interface.

## Architecture and trade-offs

The implementation is intentionally split into three layers:

1. **Runtime adapters (`mlx_runtime.py`, `mlx_engine.py`)**: handle model loading, cache IO, branch execution, and timing collection.
2. **Projection/calibration (`mlx_projection.py`, `mlx_calibrate.py`)**: fit and apply RoPE-aware ridge maps from source KV states to target KV states.
3. **Evaluation/UI (`mac_evaluate.py`, `mac_dashboard.py`)**: run four-strategy comparisons and expose results through a local dashboard.

Key trade-offs:

- **Speed vs robustness:** projected handoff recomputes a short suffix (`0/32/128`) to stabilize the target cache before continuation.
- **Memory vs quality:** top-k source-layer selection defaults to `k=4` for Mac memory safety; larger `k` may improve fit but can exceed practical memory/time budgets.
- **Repeatability vs throughput:** calibration uses streaming sufficient statistics and pinned model revisions; quality gates require held-out validation before mapper artifacts are accepted.

## Reproducibility and validation

- Python support is `3.11–3.13` (`pyproject.toml`).
- Mapper artifacts include provenance metadata (`mapper_format_version=2`, model IDs/revisions, corpus hash, train/validation counts, projection validation flags).
- Portable CPU-only unit tests (no MLX model download required) are exercised in GitHub Actions via `.github/workflows/portable-tests.yml`.

Local portable test command:

```bash
python -m pip install -e '.[test]'
pytest -q tests/test_boundary.py tests/test_calibrate.py tests/test_identity.py tests/test_mapper.py tests/test_rope.py tests/test_task_grader.py
```

## Acknowledgments

This project builds on the KV-transfer research direction and the open-source community's work on model inference. Qwen3 model artifacts are provided through Hugging Face's `mlx-community` organization.
