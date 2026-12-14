"""Check the agent tool against the recorded symbol-mode rankings."""
import argparse
import sys
from pathlib import Path

from agent_retrieval import CONFIG, CORPUS, LIMIT, RetrievalWorker
from run_agent import DocumentationTools
from run_inference import read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rankings", type=Path, default=Path("resultats/recherche.jsonl"))
    parser.add_argument("--retrieval-python", type=Path, default=sys.executable)
    parser.add_argument("--encoder", type=Path)
    args = parser.parse_args()
    questions = {row["id"]: row["question"] for row in read_rows(Path("data/questions.jsonl"))}
    tasks = {row["id"]: row["enonce"] for row in read_rows(Path("data/taches.jsonl"))}
    queries = questions | tasks
    expected = {row["qid"]: row["passages"][:LIMIT] for row in read_rows(args.rankings)
                if row["config"] == CONFIG and row["qid"] in queries}
    if not questions.keys() <= expected.keys():
        parser.error("Provide the recorded rankings for all benchmark questions")
    with RetrievalWorker(args.retrieval_python, args.encoder) as retrieval:
        tools = DocumentationTools(read_rows(CORPUS), retrieval.search)
        for key, ranked in expected.items():
            actual = retrieval.search(queries[key])
            if actual != ranked:
                raise RuntimeError(f"Ranked passages differ for {key}")
            output = tools.dispatch("recherche", {"query": queries[key]})
            if output["status"] != "ok" or [p["id"] for p in output["output"]] != [p["id"] for p in ranked]:
                raise RuntimeError(f"Agent tool returned different passage IDs for {key}")
    print(f"Agent retrieval matches {CONFIG} for {len(expected)} benchmark queries.")


if __name__ == "__main__":
    main()
