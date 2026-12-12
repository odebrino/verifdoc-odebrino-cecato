"""Check data invariants before scoring or requesting student sign-off."""
import ast
import json
import sys
from collections import Counter
from pathlib import Path

from run_inference import read_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluer import est_pertinent, symbole_existe

QUOTAS = dict(parametre=6, defaut=6, exception=6, comparaison=5, reformulation=6, inexistant=6)


def unique(rows):
    assert len({row["id"] for row in rows}) == len(rows), "Duplicate input ID"


def main():
    corpus = read_rows(Path("data/corpus/uncertainties.jsonl"))
    questions = read_rows(Path("data/questions.jsonl"))
    tasks = read_rows(Path("data/taches.jsonl"))
    train = read_rows(Path("data/lora/train.jsonl"))
    held = read_rows(Path("data/lora/test.jsonl"))
    for rows in (corpus, questions, tasks, train, held):
        unique(rows)
    passages = [dict(symbole=row["id"], texte=row["doc"]) for row in corpus]
    kinds = Counter(row["type"] for row in questions)
    assert len(questions) >= 40 and all(kinds[key] >= minimum for key, minimum in QUOTAS.items())
    assert sum(row["origine"] == "ia_relue" for row in questions) <= len(questions) / 4
    for row in questions:
        assert bool(row["preuves"]) == (row["type"] != "inexistant"), row["id"]
        assert all(any(est_pertinent(passage, proof) for passage in passages) for proof in row["preuves"]), row["id"]
        assert all(symbole_existe(symbol) for symbol in row["symboles_attendus"]), row["id"]
        if row["type"] == "reformulation":
            assert all(symbol.rsplit(".", 1)[-1].lower() not in row["question"].lower()
                       for symbol in row["symboles_attendus"]), row["id"]
    assert len(tasks) >= 15 and sum(row["difficulte"] == "difficile" for row in tasks) >= 5
    for row in tasks:
        assert any(isinstance(node, ast.Assert) for node in ast.walk(ast.parse(row["tests"]))), row["id"]
    assert len(train) >= 150 and len(held) >= 30
    assert {row["api"] for row in train}.isdisjoint(row["api"] for row in held)
    for row in train + held:
        target = json.loads(row["messages"][-1]["content"])
        assert set(target) == {"reponse", "symboles", "code"}, row["id"]
        assert all(symbole_existe(symbol) for symbol in target["symboles"]), row["id"]
    print(f"{len(questions)} questions, {len(tasks)} tasks, {len(train)} train and {len(held)} held-out format rows")


if __name__ == "__main__":
    main()
