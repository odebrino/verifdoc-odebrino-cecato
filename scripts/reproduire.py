"""Reproduce report material or repeat local experiments into a new directory."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def run(script, *args, interpreter=sys.executable, env=None, stdout=None):
    subprocess.run([interpreter, SCRIPTS / script, *map(str, args)], cwd=ROOT, env=env, stdout=stdout, check=True)


def complete(args, output):
    if not args.smollm2_model or not args.qwen3 or not args.model_python:
        raise ValueError("Complete runs require --smollm2-model, --qwen3 and --model-python")
    raw = output / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    cuda = os.environ.copy()
    cpu = dict(cuda, OLLAMA_HOST=args.ollama_cpu or cuda.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    questions, tasks = ROOT / "data/questions.jsonl", ROOT / "data/taches.jsonl"
    corpus, typed = ROOT / "data/corpus/uncertainties.jsonl", ROOT / "data/drafts/hypotheses/typed-queries.jsonl"
    ranks = raw / "rankings.jsonl"
    run("check_benchmarks.py")
    run("check_sandbox.py")
    with (output / "tokenisation.json").open("w") as out:
        run("compare_tokenizers.py", "--questions", questions, "--qwen3", args.qwen3.resolve(),
            "--smollm2", args.smollm2_model.resolve(), stdout=out)
    perplexity_args = ("--local-model", args.perplexity_model.resolve()) if args.perplexity_model else ()
    run("score_perplexity.py", *perplexity_args, "--device", args.model_device,
        "--output", output, interpreter=args.model_python.absolute())
    run("train_format.py", "--model-path", args.smollm2_model.resolve(), "--adapter", output / "adapter",
        "--device", args.model_device, "--output", output, interpreter=args.model_python.absolute())
    encoder_args = ("--model-path", args.encoder.resolve()) if args.encoder else ()
    run("rank_passages.py", corpus, ranks, questions, tasks, typed, *encoder_args,
        interpreter=args.model_python.absolute())
    with (output / "recherche.jsonl").open("w") as out, ranks.open() as source:
        for line in source:
            if json.loads(line)["qid"].startswith("Q"):
                out.write(line)
    run("test_hypotheses.py", "--rankings", ranks, "--output", output)
    for temperature in ("0", "0.4", "0.8", "1.2"):
        run("run_inference.py", "tasks", raw / "decoding.jsonl", tasks, "--temperature", temperature,
            "--trials", 5, env=cpu)
    run("compare_quantization.py", tasks, raw / "quantization.jsonl", env=cpu)
    generation = output / "generation.jsonl"
    run("run_inference.py", "questions", generation, questions, env=cuda)
    rank_args = ("--retrieval", ranks, "--ranking", "rrf_symbol", "--tokenizer", args.qwen3.resolve())
    for k in (1, 3, 5, 8):
        run("run_inference.py", "questions", generation, questions, *rank_args, "--k", k, env=cuda)
    run("run_inference.py", "tasks", raw / "agent-plain.jsonl", tasks, "--trials", 5, env=cuda)
    run("run_inference.py", "tasks", raw / "agent-rag.jsonl", tasks, "--trials", 5, *rank_args, "--k", 5, env=cuda)
    agent_encoder = ("--encoder", args.encoder.resolve()) if args.encoder else ()
    run("run_agent.py", tasks, raw / "agent.jsonl", "--retrieval-python", args.model_python.absolute(),
        *agent_encoder, env=cuda)
    run("finalize_tasks.py", raw, output)
    run("test_hypotheses.py", "--decoding", output / "decoding.jsonl", "--output", output)
    run("check_defenses.py", "--output", output)
    run("reproduce_tables.py", "--results", output, "--output", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rapide", action="store_true")
    mode.add_argument("--complet", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-python", type=Path)
    parser.add_argument("--model-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--qwen3", type=Path)
    parser.add_argument("--smollm2-model", type=Path)
    parser.add_argument("--perplexity-model", type=Path, help="Local copy of the pinned SmolLM2-135M scorer")
    parser.add_argument("--encoder", type=Path, help="Local copy of the pinned E5 checkpoint")
    parser.add_argument("--ollama-cpu")
    args = parser.parse_args()
    if args.complet:
        if not args.output:
            parser.error("--complet requires an external output directory")
        output = args.output.resolve()
        if output.is_relative_to(ROOT):
            parser.error("--complet output must be outside the repository")
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            parser.error("--complet requires a new or empty output directory")
        complete(args, output)
    else:
        output = (args.output or ROOT / "resultats").resolve()
        run("check_benchmarks.py")
        run("reproduce_tables.py", "--output", output)
        run("reproduce_grade_follow_up.py", "--output", output)


if __name__ == "__main__":
    main()
