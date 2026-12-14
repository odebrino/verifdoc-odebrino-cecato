# VérifDoc for uncertainties

ENSTA Group 2 · Rafael Ode Brino and Felipe Cecato · December 2026

VérifDoc is a local documentation assistant for `uncertainties==3.2.3`. It retrieves English API documentation, returns cited answers and can construct candidate Python functions through a bounded tool-calling loop. The shared-calibration example shows why correlation matters when subtracting two measurements.

## Run locally

For the sandbox and official replay, install system Python, Bubblewrap and util-linux on Linux. Use a virtual environment based on `/usr/bin/python3`. The host must allow the Bubblewrap user namespace. Install a LaTeX distribution with pdfLaTeX, `latexmk` and the packages imported by `rapport/rapport.tex` to rebuild the report. An unpacked source archive is sufficient for these offline checks.

```bash
/usr/bin/python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python evaluer.py demo
python scripts/check_sandbox.py
python data/examples/shared_calibration.py
python scripts/check_benchmarks.py
```

### Model setup

Install Python 3.12 with your package manager or a standalone Python distribution and make `python3.12` available on PATH. Install Ollama for Linux and `curl` to record the full digests. If a local Ollama service is not already running, start it with `ollama serve` in a separate terminal. In the setup shell run:

```bash
python3.12 --version
ollama pull qwen3:1.7b
ollama pull qwen3:1.7b-q8_0
ollama list
curl -fsS "${OLLAMA_HOST:-http://127.0.0.1:11434}/api/tags"
MODEL_ENV="$(mktemp -d)"
python3.12 -m venv "$MODEL_ENV"
MODEL_PY="$MODEL_ENV/bin/python"
```

Compare the full digests with `verifdoc.json` before using the tags in a measured experiment. Choose one PyTorch installation for the model environment. The CPU wheel supports the lookup, retrieval and coding smoke examples. The measured CUDA setup used Python 3.12.16, PyTorch 2.8.0 with CUDA 12.8 and a compatible NVIDIA GPU and driver.

```bash
# CPU smoke and retrieval
"$MODEL_PY" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'

# CUDA experiments, in place of the CPU install above
"$MODEL_PY" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0+cu128'
```

```bash
"$MODEL_PY" -m pip install -r requirements.txt -r requirements-models.txt
"$MODEL_PY" -m pip check
"$MODEL_PY" -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

For a documentation answer, use the model environment and the cached multilingual E5 and Qwen3 tokenizer. Use the same model environment for a one-shot grounded coding candidate. Use the system-based environment for the bounded agent so it can launch the sandbox. The agent uses the measured symbol-mode reciprocal-rank fusion index through a local process in the model environment and returns a candidate program and its trace. Prepare the pinned E5 checkpoint in the local cache or supply its snapshot directory with `--encoder`.

```bash
"$MODEL_PY" scripts/ask_verifdoc.py \
  "How can I obtain the shared covariance of two uncertain readings?"
SMOKE_DIR="$(mktemp -d)"
TASK="Write reading_std(x) using uncertainties.std_dev(x) for an exact or uncertain scalar."
"$MODEL_PY" scripts/ask_verifdoc.py --task "$TASK" > "$SMOKE_DIR/one-shot.json"
python scripts/ask_verifdoc.py --agent --retrieval-python "$MODEL_PY" "$TASK" > "$SMOKE_DIR/agent.json"
python scripts/check_coding_example.py "$SMOKE_DIR/one-shot.json" "$SMOKE_DIR/agent.json"
```

Set `OLLAMA_HOST` to the full HTTP URL when the local endpoint differs from `http://127.0.0.1:11434`. The documentation command also accepts `--encoder` and `--tokenizer` for pre-cached checkpoints. Published repository data contains documentation, prompts, trajectories and model outputs. Model weights and the adapter stay in a separate local cache.

The coding smoke check calls `reading_std` on an exact and an uncertain scalar through the sandbox. The benchmark uses its own frozen task statements and reports the measured success rates.

### Hardware (matériel)

Reference machine: Arch Linux, Intel Core i9-13900H, 15.3 GiB usable RAM, NVIDIA GeForce RTX 4060 Laptop GPU. Decoding and paired quantization measurements used Ollama 0.40.18 on CPU. The matched generation and three-condition agent runs used Ollama 0.40.21 with CUDA. The same Q4 weights and prompt protocol are used within each comparison. The E5 ranking ran on CPU. The causal scorer and LoRA used CUDA on the local GPU. Model names, revisions and roles are recorded in `verifdoc.json` and raw results.

## Reproduce the report

```bash
python scripts/reproduire.py --rapide
python scripts/replay_course.py --report resultats/tableaux/replay-course.md
python scripts/replay_course.py --results resultats/coding-budget/one-shot-256.jsonl
python scripts/replay_course.py --results resultats/coding-budget/one-shot-320.jsonl
latexmk -pdf -halt-on-error -cd rapport/rapport.tex
```

The fast command runs offline and generates `resultats/tableaux/` and `resultats/figures/` from recorded results. The replay uses the supplied evaluator in a disposable, offline Linux namespace from the system-based environment. The first replay regenerates the English table for the 225 original model trials. The other two replay the separate 75-trial output-budget conditions. To repeat the remaining verdict checks recorded in `resultats/assertion-regression.json`, pass `--results resultats/decoding.jsonl` for the CPU decoding set and `--results resultats/quantization.jsonl` for the paired quantization set. The separate `resultats/assertion-controls.json` contains recorded reference and empty-function verdicts.

For submission verification, run `python verifier_depot.py .` in a Git clone checked out at the final tag. Use `git rev-parse HEAD` to identify the checked revision and read the complete checker output. The archive is a source snapshot. It lacks Git history, tags and activity records. The official checker can exit successfully with findings.

For a new experiment run, prepare local checkpoints matching the manifest and a new or empty output directory outside the repository. The command produces fresh measurements. Human correctness judgments and manuscript error diagnoses require review of those new outputs. SmolLM2-135M scores the perplexity categories and API-name pairs. SmolLM2-360M-Instruct supplies the second tokenizer and the format adapter. The current `OLLAMA_HOST` is used for the GPU comparison, and `--ollama-cpu` identifies the CPU endpoint. Use two different server processes when the hardware differs.

```bash
OLLAMA_HOST=http://127.0.0.1:11434 python scripts/reproduire.py --complet \
  --output /path/to/new-run \
  --model-python /path/to/verifdoc-model-env/bin/python \
  --qwen3 /path/to/qwen3-tokenizer \
  --smollm2-model /path/to/smollm2-360m-instruct-checkpoint \
  --perplexity-model /path/to/smollm2-135m-checkpoint \
  --ollama-cpu http://127.0.0.1:11435
```

Verify the agent against the recorded 40 question rankings with `python scripts/check_agent_retrieval.py --retrieval-python "$MODEL_PY"`. To include the 15 coding statements, regenerate the rankings without running the remaining experiments:

```bash
RANK_DIR="$(mktemp -d)"
"$MODEL_PY" scripts/rank_passages.py data/corpus/uncertainties.jsonl "$RANK_DIR/rankings.jsonl" \
  data/questions.jsonl data/taches.jsonl
python scripts/check_agent_retrieval.py --retrieval-python "$MODEL_PY" --rankings "$RANK_DIR/rankings.jsonl"
```

The base and adapter follow-up rows and adapter checksum are in `resultats/format-budget/`. To repeat the 128-token CUDA evaluation with the pinned SmolLM2-360M-Instruct weights and the saved adapter from the original run:

```bash
"$MODEL_PY" scripts/evaluate_format_budget.py --model-path /path/to/smollm2-360m-instruct-checkpoint \
  --adapter /path/to/saved-adapter --device cuda --budget 128 --output /path/to/new-format.jsonl
```

Use `--device cpu` for the CPU condition. Add `--case H11-1 --case H11-2 --adapter-only` and pass both `--budget 100 --budget 128` for the two-case spot-check. Each command needs a new output file.

For a fresh one-shot coding budget trial, use a dedicated Ollama process, pull `qwen3:4b-instruct-2507-q4_K_M` and run the complete saved request order. The repeat verifies the model digest and changes only the generation cap. A cold subset can start with a different prompt-cache state and produce different candidates. The replay uses the frozen assertions locally.

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
CODING_DIR="$(mktemp -d)"
python scripts/rerun_coding_budget.py resultats/coding-budget/one-shot-256.jsonl \
  "$CODING_DIR/candidates.jsonl" --budget 320
python scripts/replay_tasks.py data/taches.jsonl "$CODING_DIR/candidates.jsonl" "$CODING_DIR/scored.jsonl"
```

For a new manual accuracy worksheet, export to a new private filename with `python scripts/review_generation.py /path/to/private/new-review.csv`. The export has blank reviewer fields. For import, use the reviewer-populated private worksheet and a new scratch destination:

```bash
python scripts/review_generation.py /path/to/private/approved-review.csv \
  --results resultats/generation.jsonl --output /path/to/private/reviewed-generation.jsonl
```

The importer verifies the frozen questions, answers and supplied passages and transfers only the approved correctness labels. See the [final report](rapport/rapport.pdf) and the [two-page project plan](plan/livrable-1-plan.pdf).

## Follow-up measurements

The December 13 follow-up contains a paired coding comparison and two controlled tests of documentation integrity. The protocols, replay commands and raw results are under [grade-follow-up](resultats/grade-follow-up/README.md). The fast reproduction command also rebuilds these tables.

## Materials and license

The original code is MIT. The library documentation is distributed under its upstream license, included in `data/`. [Sources and counts](data/SOURCES.md) identifies the extracted and original material. The supplied course utilities retain their original notices. 
