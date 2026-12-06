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

The reference machine runs Arch Linux on an Intel Core i9-13900H with 15.3 GiB of usable RAM and an NVIDIA GeForce RTX 4060 Laptop GPU. Planned models and roles are recorded in `verifdoc.json`.

## Tokenizer comparison

After installing the requirements, run `python scripts/compare_tokenizers.py` from the repository root. The script downloads the pinned tokenizer files on first use and prints JSON. Local copies of the files can be supplied with `--qwen3` and `--smollm2`. The pilot uses six draft questions. Use `--questions data/questions.jsonl` once the benchmark questions are available. See the [pilot results](resultats/tokenisation.md) for the measurements and their scope.

## Materials

The course kit provides the documentation extract in `data/corpus/`, the extractor in `outils/`, the evaluator and the repository checker. Run `python verifier_depot.py .` before each milestone. The checker covers the full project, including later deliverables.

Original project code is licensed under MIT. The library documentation is distributed under its upstream license, included in `data/`. The supplied course utilities retain their original notices.
