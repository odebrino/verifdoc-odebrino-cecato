"""Export a common review sample or apply explicit review decisions."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from run_inference import read_rows


def export(path, generation, questions):
    by_type = defaultdict(list)
    for row in questions:
        by_type[row["type"]].append(row["id"])
    sample = set(by_type.pop("inexistant"))
    randomizer = random.Random(20261212)
    for kind, ids in sorted(by_type.items()):
        sample.update(randomizer.sample(sorted(ids), 2 if kind == "comparaison" else 3))
    lookup = {row["id"]: row for row in questions}
    with path.open("x", newline="") as out:
        fields = ["config", "qid", "question", "expected", "answer", "provided_passage_ids", "exacte", "reviewer", "note", "provided_passages"]
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        for row in generation:
            if row["qid"] in sample:
                source = lookup[row["qid"]]
                writer.writerow(dict(config=row["config"], qid=row["qid"], question=source["question"],
                                     expected=source["reponse_attendue"], answer=row["reponse"],
                                     provided_passage_ids=" ".join(p["id"] for p in row["passages_fournis"]),
                                     exacte="" if row["exacte"] is None else str(row["exacte"]).lower(),
                                     reviewer="", note="",
                                     provided_passages=json.dumps(row["passages_fournis"], ensure_ascii=False)))


def apply(path, generation, questions, output):
    indexed = {(row["config"], row["qid"]): row for row in generation}
    reference = {row["id"]: row for row in questions}
    with path.open(newline="") as source:
        updates = set()
        for entry in csv.DictReader(source):
            choice = entry["exacte"].strip().lower()
            if not choice:
                continue
            key = entry["config"], entry["qid"]
            if key not in indexed:
                raise ValueError(f"{key}: no matching response in the evaluation")
            row = indexed[key]
            if key in updates or choice not in {"true", "false"} or not entry["reviewer"].strip():
                raise ValueError(f"{key}: expected one decision with a reviewer")
            if row["reponse"] != entry["answer"]:
                raise ValueError(f"{key}: answer differs from reviewed text")
            question = reference[entry["qid"]]
            if entry["question"] != question["question"] or entry["expected"] != question["reponse_attendue"]:
                raise ValueError(f"{key}: question or expected answer differs from reviewed text")
            if json.loads(entry.get("provided_passages") or "null") != row["passages_fournis"]:
                raise ValueError(f"{key}: supplied passages differ from the review sheet")
            row["exacte"] = choice == "true"
            updates.add(key)
    with output.open("x") as target:
        for row in generation:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("--results", type=Path, default=Path("resultats/generation.jsonl"))
    parser.add_argument("--output", type=Path, help="Import reviewed decisions into a new result file")
    args = parser.parse_args()
    generation = read_rows(args.results)
    questions = read_rows(Path("data/questions.jsonl"))
    try:
        if args.output:
            apply(args.review, generation, questions, args.output)
        else:
            export(args.review, generation, questions)
    except FileExistsError as error:
        parser.error(f"Choose a new destination. The file already exists: {error.filename}")


if __name__ == "__main__":
    main()
