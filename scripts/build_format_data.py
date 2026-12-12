"""Build disjoint training and held-out examples from the API corpus."""
import argparse
import json
from pathlib import Path

from run_inference import read_rows

INSTRUCTION = "Use the supplied documentation. Return one JSON object with reponse, symboles and code. Use fully qualified API names."
PROMPTS = (
    "Which library symbol is documented here?",
    "Summarize the API entry and identify the documented symbol.",
    "Give the exact symbol for this API and a brief description of its purpose.",
)
HELD_OUT = (
    "Record the documented API name and explain its purpose briefly.",
    "Extract the full importable name and describe what the entry provides.",
)


def split(corpus, excluded):
    eligible = [row for row in sorted(corpus, key=lambda row: row["id"])
                if row["id"] not in excluded and row["doc"].strip()]
    held = eligible[::4][:15]
    held_names = {row["id"] for row in held}
    training = [row for row in eligible if row["id"] not in held_names]
    return training, held


def make_rows(records, prompts, prefix):
    for index, row in enumerate(records, 1):
        symbol = row["id"]
        doc = " ".join(row["doc"].split())
        summary = doc.split(". ", 1)[0].strip().rstrip(".") + "."
        evidence = f"{symbol}{row.get('signature') or ''}\n{doc[:420]}"
        target = json.dumps({"reponse": summary, "symboles": [symbol], "code": ""}, ensure_ascii=False)
        for j, prompt in enumerate(prompts, 1):
            yield {"id": f"{prefix}{index:02d}-{j}", "api": symbol, "messages": [
                {"role": "system", "content": INSTRUCTION},
                {"role": "user", "content": f"{prompt}\n\n{evidence}"},
                {"role": "assistant", "content": target},
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/lora"))
    args = parser.parse_args()
    aliases = read_rows(Path("data/drafts/hypotheses/alias-pairs.jsonl"))
    excluded = {item["original_symbol"] for item in aliases}
    training, test = split(read_rows(Path("data/corpus/uncertainties.jsonl")), excluded)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows, minimum in (("train", make_rows(training, PROMPTS, "L"), 150),
                                ("test", make_rows(test, HELD_OUT, "H"), 30)):
        rows = list(rows)
        if len(rows) < minimum:
            raise ValueError(f"{name} needs {minimum} rows, found {len(rows)}")
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        (args.output / f"{name}.jsonl").write_text(payload)


if __name__ == "__main__":
    main()
