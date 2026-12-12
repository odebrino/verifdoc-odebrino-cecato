"""Ask the local documentation assistant or request a bounded coding run."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from run_agent import DocumentationTools, run_trial
from run_inference import api, budget_passages, make_request, question_reply, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--task", action="store_true")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--passages", type=int, default=1, choices=range(1, 11))
    args = parser.parse_args()
    corpus = read_rows(Path("data/corpus/uncertainties.jsonl"))
    if args.task:
        print(json.dumps(run_trial(DocumentationTools(corpus), args.query, 1, 3), ensure_ascii=False))
        return
    from transformers import AutoTokenizer

    from rank_passages import Encoder, Ranker, chunk_corpus
    encoder = Encoder(args.encoder)
    passages = chunk_corpus(corpus, "symbol")
    ranker = Ranker(passages, encoder.embed([p["texte"] for p in passages], "passage"))
    query_embedding = encoder.embed([args.query], "query")[0]
    selected = ranker.rank(args.query, query_embedding, limit=args.passages)["rrf"]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or "Qwen/Qwen3-1.7B",
                                              revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    options = SimpleNamespace(kind="questions", model="qwen3:1.7b", temperature=0.0)
    row = {"question": args.query}
    filtered = budget_passages(options, row, selected, tokenizer)
    result = api("chat", make_request(options, row, 1, filtered))
    print(json.dumps(question_reply(result["message"]["content"], filtered), ensure_ascii=False))


if __name__ == "__main__":
    main()
