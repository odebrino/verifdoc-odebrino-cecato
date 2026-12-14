"""Ask the local documentation assistant or request a bounded coding run."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from agent_retrieval import RetrievalWorker
from run_agent import DocumentationTools, extract_code, run_trial
from run_inference import api, budget_passages, make_request, question_reply, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--task", action="store_true", help="Generate a one-shot grounded code candidate")
    mode.add_argument("--agent", action="store_true", help="Run the bounded tool-calling comparison")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--retrieval-python", type=Path, default=sys.executable)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--passages", type=int, choices=range(1, 11))
    args = parser.parse_args()
    corpus = read_rows(Path("data/corpus/uncertainties.jsonl"))
    if args.agent:
        with RetrievalWorker(args.retrieval_python, args.encoder) as retrieval:
            result = run_trial(DocumentationTools(corpus, retrieval.search), args.query, 1, 3)
            result["retrieval"] = retrieval.fingerprint
        print(json.dumps(result, ensure_ascii=False))
        return
    from transformers import AutoTokenizer

    from rank_passages import Encoder, Ranker, chunk_corpus
    encoder = Encoder(args.encoder)
    passages = chunk_corpus(corpus, "symbol")
    ranker = Ranker(passages, encoder.embed([p["texte"] for p in passages], "passage"))
    query_embedding = encoder.embed([args.query], "query")[0]
    passage_count = args.passages or (5 if args.task else 1)
    selected = ranker.rank(args.query, query_embedding, limit=passage_count)["rrf"]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or "Qwen/Qwen3-1.7B",
                                              revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    kind = "tasks" if args.task else "questions"
    options = SimpleNamespace(kind=kind, model="qwen3:1.7b", temperature=0.0)
    row = {"enonce" if args.task else "question": args.query}
    filtered = budget_passages(options, row, selected, tokenizer)
    result = api("chat", make_request(options, row, 1, filtered))
    content = result["message"]["content"]
    if args.task:
        reply = {"code": extract_code(content), "passages": [record["id"] for record in filtered]}
    else:
        reply = question_reply(content, filtered)
    print(json.dumps(reply, ensure_ascii=False))


if __name__ == "__main__":
    main()
