"""Evaluate the frozen type-evidence and public-example comparisons."""
import argparse
import json
import sys
from pathlib import Path

from run_inference import read_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verifdoc.sandbox import execute_python


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def h2(rankings):
    queries = read_rows(Path("data/drafts/hypotheses/typed-queries.jsonl"))
    by_id = {row["qid"]: row["passages"] for row in rankings if row["config"] == "dense_symbol"}
    for query in queries:
        passages = by_id[query["id"]][:5]
        evidence = " ".join(query["evidence"].casefold().split())
        evidence_used = {row["id"]: evidence in " ".join(row["texte"].casefold().split()) for row in passages}
        ordered = sorted(passages, key=lambda row: not evidence_used[row["id"]])
        target = query["expected_symbol"]
        yield dict(id=query["id"], target=target, role=query["role"], required_type=query["required_type"],
                   ranking=[p["symbole"] for p in passages], matches=evidence_used,
                   after=[p["symbole"] for p in ordered], hit_before=passages[0]["symbole"] == target,
                   hit_after=ordered[0]["symbole"] == target)


def h3(scored):
    cases = read_rows(Path("data/drafts/hypotheses/public-cases.jsonl"))
    for case in cases:
        candidates = sorted((row for row in scored if row["tid"] == case["id"]
                            and row["config"] == "qwen3:1.7b_plain_k0_t0"), key=lambda row: row["essai"])
        if [row["essai"] for row in candidates] != list(range(1, 6)):
            raise ValueError(f"{case['id']}: five frozen candidates required")
        results = [execute_python(row["code"], case["tests"])["status"] for row in candidates]
        selected = next((index for index, result in enumerate(results) if result == "ok"), 0)
        yield dict(id=case["id"], public=results, chosen=candidates[selected]["essai"],
                   hit_before=candidates[0]["reussi"], hit_after=candidates[selected]["reussi"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rankings", type=Path)
    parser.add_argument("--decoding", type=Path)
    parser.add_argument("--output", default=Path("resultats"), type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.rankings:
        write_rows(args.output / "h2.jsonl", h2(read_rows(args.rankings)))
    if args.decoding:
        write_rows(args.output / "h3.jsonl", h3(read_rows(args.decoding)))


if __name__ == "__main__":
    main()
