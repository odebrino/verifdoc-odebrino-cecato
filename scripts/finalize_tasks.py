"""Combine complete inference records with isolated task replay scores."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from run_inference import read_rows


def store(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def verify(rows, task_ids, configurations, attempts):
    actual = {(row["tid"], row["config"], row["essai"]) for row in rows}
    expected = {(tid, config, attempt) for tid in task_ids for config in configurations
                for attempt in range(1, attempts+1)}
    if actual != expected or len(rows) != len(expected):
        raise ValueError(f"Incomplete trial matrix: {len(expected-actual)} missing, "
                         f"{len(actual-expected)} extra, {len(rows)-len(actual)} duplicate")


def recorded_scores(tasks, sources, output):
    with tempfile.TemporaryDirectory() as work:
        candidates, scores = Path(work) / "candidates.jsonl", Path(work) / "scores.jsonl"
        store(candidates, sources)
        subprocess.run([sys.executable, str(Path(__file__).with_name("replay_tasks.py")),
                        str(tasks), str(candidates), str(scores)], check=True)
        for row, score in zip(sources, read_rows(scores), strict=True):
            for field in ("reussi", "bloque", "replay_status"):
                row[field] = score[field]
        store(output, sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tasks", default=Path("data/taches.jsonl"), type=Path)
    parser.add_argument("--only", choices=("decoding", "quantization", "agent"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ids = {row["id"] for row in read_rows(args.tasks)}
    if args.only in (None, "decoding"):
        rows = read_rows(args.raw / "decoding.jsonl")
        verify(rows, ids, [f"qwen3:1.7b_plain_k0_t{t}" for t in (0, .4, .8, 1.2)], 5)
        recorded_scores(args.tasks, rows, args.output / "decoding.jsonl")
    if args.only in (None, "quantization"):
        rows = read_rows(args.raw / "quantization.jsonl")
        verify(rows, ids, ["qwen3:1.7b_plain_k0_t0", "qwen3:1.7b-q8_0_plain_k0_t0"], 1)
        recorded_scores(args.tasks, rows, args.output / "quantization.jsonl")
        metadata = (args.raw / "quantization.models.json").read_text()
        (args.output / "quantization.models.json").write_text(metadata)
    if args.only in (None, "agent"):
        rows = []
        for source, label in (("agent-plain", "plain"), ("agent-rag", "one-shot RAG"), ("agent", "agent")):
            for row in read_rows(args.raw / f"{source}.jsonl"):
                rows.append(dict(row, config=label, original_config=row["config"]))
        verify(rows, ids, ["plain", "one-shot RAG", "agent"], 5)
        recorded_scores(args.tasks, rows, args.output / "taches.jsonl")


if __name__ == "__main__":
    main()
