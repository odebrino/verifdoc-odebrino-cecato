# VérifDoc for uncertainties

ENSTA Group 2 · Rafael Ode Brino and Felipe Cecato · December 2026

VérifDoc is a local documentation assistant for `uncertainties==3.2.3`. It retrieves English API documentation, returns cited answers and can construct candidate Python functions through a bounded tool-calling loop. The shared-calibration example shows why correlation matters when subtracting two measurements.

## Run locally

Use Linux with a system Python for the sandbox runtime, Bubblewrap, util-linux, and a local Ollama server. Cache `qwen3:1.7b` and `qwen3:1.7b-q8_0` in Ollama. On the reference machine the first tag is Q4_K_M and the second is Q8_0. Record model digests before comparison.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluer.py demo
python scripts/check_sandbox.py
python data/examples/shared_calibration.py
```

Use a separate Python environment with PyTorch for model scoring, dense encoding and adapter training. The measured version used Python 3.12.16 and PyTorch 2.8.0 with CUDA 12.8. For the measured Linux CUDA setup, install Torch from its wheel index, then the pinned project model dependencies and the base requirements into that environment.

```bash
python3.12 -m venv /path/to/verifdoc-model-env
/path/to/verifdoc-model-env/bin/python -m pip install \
  --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0+cu128'
/path/to/verifdoc-model-env/bin/python -m pip install -r requirements.txt -r requirements-models.txt
```

For a documentation answer, use the model environment and the cached multilingual E5 and Qwen3 tokenizer. Use the same model environment for a one-shot grounded coding candidate. Use the system-based environment for the bounded agent so it can launch the sandbox. The agent uses the measured symbol-mode reciprocal-rank fusion index through a local process in the model environment and returns a candidate program and its trace. Prepare the pinned E5 checkpoint in the local cache or supply its snapshot directory with `--encoder`.

```bash
/path/to/verifdoc-model-env/bin/python scripts/ask_verifdoc.py \
  "How can I obtain the shared covariance of two uncertain readings?"
/path/to/verifdoc-model-env/bin/python scripts/ask_verifdoc.py --task \
  "Write reading_std(x) using uncertainties.std_dev(x) for an exact or uncertain scalar."
python scripts/ask_verifdoc.py --agent --retrieval-python /path/to/verifdoc-model-env/bin/python \
  "Write reading_std(x) using uncertainties.std_dev(x) for an exact or uncertain scalar."
```

Set `OLLAMA_HOST` when the local Ollama endpoint differs from `http://127.0.0.1:11434`. The documentation command also accepts `--encoder` and `--tokenizer` for pre-cached checkpoints. Published repository data contains documentation, prompts, trajectories and model outputs. Model weights and the adapter stay in a separate local cache.

The coding example supplies the relevant API explicitly. For a candidate function, check that `reading_std(2.0)` returns `0.0` and that `reading_std(ufloat(2.0, 0.1))` returns `0.1` in the sandbox. The benchmark uses its frozen task statements and reports the measured success rates.

### Hardware (matériel)

Reference machine: Arch Linux, Intel Core i9-13900H, 15.3 GiB usable RAM, NVIDIA GeForce RTX 4060 Laptop GPU. Decoding and paired quantization measurements used Ollama 0.40.18 on CPU. The matched generation and three-condition agent runs used Ollama 0.40.21 with CUDA. The same Q4 weights and prompt protocol are used within each comparison. The E5 ranking ran on CPU. The causal scorer and LoRA used CUDA on the local GPU. Model names, revisions and roles are recorded in `verifdoc.json` and raw results.

## Reproduce the report

```bash
python scripts/reproduire.py --rapide
latexmk -pdf -cd rapport/rapport.tex
python verifier_depot.py .
python scripts/replay_course.py
```

The fast command runs offline. It generates `resultats/tableaux/` and `resultats/figures/` from recorded results. The supplied evaluator's task replay is invoked inside a disposable, offline Linux namespace by `scripts/replay_course.py`. The official checker prints findings even when the process exits successfully. Inspect the report for the grading conditions that still need manual evidence.

For a new experiment run, prepare local checkpoints matching the manifest and pass separate output and model paths. SmolLM2-135M scores the perplexity categories and API-name pairs. SmolLM2-360M-Instruct supplies the second tokenizer and the format adapter. The current `OLLAMA_HOST` is used for the GPU comparison, and `--ollama-cpu` identifies the CPU endpoint. Use two different server processes if the hardware differs. A complete run takes longer than the offline report build and writes a new set of results outside the repository.

```bash
OLLAMA_HOST=http://127.0.0.1:11434 python scripts/reproduire.py --complet \
  --output /path/to/new-run \
  --model-python /path/to/verifdoc-model-env/bin/python \
  --qwen3 /path/to/qwen3-tokenizer \
  --smollm2-model /path/to/smollm2-360m-instruct-checkpoint \
  --perplexity-model /path/to/smollm2-135m-checkpoint \
  --ollama-cpu http://127.0.0.1:11435
```

Verify the agent against the recorded retrieval results with
`python scripts/check_agent_retrieval.py --retrieval-python /path/to/verifdoc-model-env/bin/python`.
Use `--rankings /path/to/raw/rankings.jsonl` from a complete run to include the coding task queries.

Run `python scripts/check_benchmarks.py` to validate input sizes, task assertions and split boundaries. For manual accuracy review, export a worksheet to a private location outside the repository with `python scripts/review_generation.py /path/to/private/answer-review.csv`. The importer checks the frozen stimuli and transfers only correctness labels. See the [final report](rapport/rapport.pdf) and the [two-page project plan](plan/livrable-1-plan.pdf).

## Materials and license

The original code is MIT. The library documentation is distributed under its upstream license, included in `data/`. [Sources and counts](data/SOURCES.md) identifies the extracted and original material. The supplied course utilities retain their original notices.
