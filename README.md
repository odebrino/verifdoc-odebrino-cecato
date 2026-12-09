# VérifDoc for uncertainties

Rafael Ode Brino and Felipe Cecato · Group 2 · ENSTA, December 2026

We are building a local assistant that answers questions in English about the Python package `uncertainties`, cites the relevant documentation and checks generated code. A motivating case is the difference between two sensor readings that share a calibration error.

The project uses English for documentation, evaluation questions, prompts, and assistant responses.

## Project plan

The first deliverable is [the project plan](plan/livrable-1-plan.pdf), with its [LaTeX source](plan/livrable-1-plan.tex). Build it from the repository root with `latexmk -pdf -cd plan/livrable-1-plan.tex`.

## Getting started

On Linux, use the following commands to install the library and run the course evaluator's built-in demonstration.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluer.py demo
```

### Hardware (matériel)

The reference machine runs Arch Linux on an Intel Core i9-13900H with 15.3 GiB of usable RAM and an NVIDIA GeForce RTX 4060 Laptop GPU. Planned models and roles are recorded in `verifdoc.json`.

## Tokenizer comparison

After installing the requirements, run `python scripts/compare_tokenizers.py` from the repository root. The script downloads the pinned tokenizer files on first use and prints JSON. Local copies of the files can be supplied with `--qwen3` and `--smollm2`. The pilot uses the draft questions. Use `--questions data/questions.jsonl` once the benchmark questions are available. See the [pilot results](resultats/tokenisation.md) for the measurements and their scope.

## Materials

The course kit provides the documentation extract in `data/corpus/`, the extractor in `outils/`, the evaluator and the repository checker. Run `python verifier_depot.py .` before each milestone. The checker covers the full project, including later deliverables.

Original project code is licensed under MIT. The library documentation is distributed under its upstream license, included in `data/`. The supplied course utilities retain their original notices.

## Reproducing the December 9 pilot

Run from the repository root in the project environment. The reference Arch Linux laptop runs the installed Ollama build on its CPU. Set OLLAMA_HOST to the local HTTP server address if it differs from http://127.0.0.1:11434. The pilot uses qwen3:1.7b and stores raw responses separately from final result files.

- Run `python scripts/reproduire.py --rapide` to recalculate the available tables and course checks.
- With Ollama running, use `python scripts/run_inference.py questions resultats/pilote/plain.jsonl data/drafts/questions-felipe.jsonl data/drafts/questions-rafael.jsonl` for the plain answers. Completed trials resume only when the request and model digest match.
- For passage-assisted generation add `--retrieval FILE --ranking CONFIG --k N` and use the pinned Qwen3 tokenizer. Each passage keeps its ID. The runner caps passage lengths until the rendered prompt fits the context budget with room for generation.
- Use `python scripts/check_sandbox.py` on Arch Linux with Bubblewrap, util-linux and a system-based project interpreter. The sandbox exposes read-only system libraries and a disposable working directory, isolates the network and caps CPU time, memory and output. The Python import filter checks explicit imports. Isolation relies on Linux and Bubblewrap. These checks cover the tested controls and do not establish protection against a hostile kernel or a compromised dependency.
- For reviewed, student-authored tests use `python scripts/replay_tasks.py TASKS CANDIDATES OUTPUT`. Only the task statement is sent during code generation. The assertions run during isolated replay. The runner reports missing tests before writing scores.
- Use `python scripts/compare_quantization.py data/drafts/taches-rafael.jsonl resultats/pilote/quantization.jsonl` for the paired Q4/Q8 timing pilot after both Ollama variants are available. Each model gets one warm-up and the same eight unscored task statements.
- `python scripts/reproduire.py --complet --output PATH` reruns the currently available plain-answer, four-temperature and quantization pilots into the selected directory. Final RAG and agent experiments require the team's frozen inputs.
