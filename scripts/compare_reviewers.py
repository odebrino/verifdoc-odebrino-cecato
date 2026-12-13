"""Summarize independent judgments using the private worksheet key."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def summarize(results):
    pairs = Counter((first, second) for first, second, _ in results)
    total = len(results)
    observed = (pairs[True, True] + pairs[False, False]) / total
    expected = sum(sum(first == label for first, _, _ in results)
                   * sum(second == label for _, second, _ in results) for label in (True, False)) / total**2
    return {
        "responses": total,
        "first_correct": sum(first for first, _, _ in results),
        "second_correct": sum(second for _, second, _ in results),
        "agreement": observed,
        "cohen_kappa": (observed - expected) / (1 - expected) if expected < 1 else None,
        "citation_judgments": Counter(citation for _, _, citation in results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("completed_sheet", type=Path)
    parser.add_argument("original_sheet", type=Path)
    parser.add_argument("private_key", type=Path)
    args = parser.parse_args()
    key = json.loads(args.private_key.read_text())
    with args.original_sheet.open(encoding="utf-8-sig", newline="") as file:
        original = {row["response_id"]: row for row in csv.DictReader(file)}
    with args.completed_sheet.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != len(key) or {row["response_id"] for row in rows} != key.keys() or original.keys() != key.keys():
        parser.error("Expected one completed judgment for every original response")
    groups, disagreements = {}, []
    for row in rows:
        response_id = row["response_id"]
        record = key[response_id]
        for field in ("question", "expected_answer", "model_answer", "cited_passages"):
            if row[field] != original[response_id][field]:
                parser.error(f"{response_id}: reviewed {field} differs from the original")
        correct = row["correct"].strip().casefold()
        citation = row["citation_support"].strip().casefold()
        if correct not in {"yes", "no"} or citation not in {"supported", "partial", "unsupported", "not_applicable"}:
            parser.error(f"{response_id}: missing or invalid judgment")
        second = correct == "yes"
        first = record["first_grade"]
        groups.setdefault(record["config"], []).append((first, second, citation))
        if first != second:
            disagreements.append({"response_id": response_id, "qid": record["qid"], "config": record["config"],
                                  "first_correct": first, "second_correct": second})
    result = {"overall": summarize([entry for group in groups.values() for entry in group]),
              "by_configuration": {config: summarize(group) for config, group in sorted(groups.items())},
              "disagreements": disagreements}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
