"""Generate full retrieval runs over the same queries and passage collections."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from run_inference import read_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verifdoc.retrieval import Ranker, chunk_corpus

MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


class Encoder:
    def __init__(self, path=None, device="cpu"):
        self.tokenizer = AutoTokenizer.from_pretrained(path or MODEL, revision=REVISION)
        self.model = AutoModel.from_pretrained(path or MODEL, revision=REVISION).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def embed(self, texts, role):
        out = []
        for start in range(0, len(texts), 16):
            tokens = self.tokenizer([f"{role}: {t}" for t in texts[start:start + 16]],
                                    padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
            states = self.model(**tokens).last_hidden_state
            mask = tokens.attention_mask.unsqueeze(-1)
            pooled = (states * mask).sum(dim=1) / mask.sum(dim=1)
            out.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
        return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("queries", type=Path, nargs="+")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    corpus = read_rows(args.corpus)
    queries = [row for path in args.queries for row in read_rows(path)]
    if not queries or len({query["id"] for query in queries}) != len(queries):
        parser.error("Query IDs must be unique and nonempty")
    texts = [query.get("question", query.get("enonce")) for query in queries]
    encoder = Encoder(args.model_path, args.device)
    query_embeddings = encoder.embed(texts, "query")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w") as out:
        for scheme in ("symbol", "window"):
            passages = chunk_corpus(corpus, scheme)
            ranker = Ranker(passages, encoder.embed([p["texte"] for p in passages], "passage"))
            for query, source, vector in zip(queries, texts, query_embeddings):
                for name, ranking in ranker.rank(source, vector).items():
                    row = {"qid": query["id"], "config": f"{name}_{scheme}", "passages": ranking}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
