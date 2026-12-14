"""Rank versioned documentation passages."""
import math
import re
from collections import Counter

import numpy as np


def terms(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk_corpus(corpus, scheme, width=90, overlap=30):
    passages = []
    for row in corpus:
        symbol = row["id"]
        header = symbol + (row.get("signature") or "")
        if scheme == "symbol":
            blocks = [row["doc"]] if len(row["doc"].split()) <= 260 else [
                match.group(0) for match in re.finditer(r"(?:\S+\s*){1,220}", row["doc"])
            ]
        elif scheme == "window":
            words = row["doc"].split()
            blocks = [" ".join(words[start:start + width]) for start in range(0, max(1, len(words) - overlap), width - overlap)]
        else:
            raise ValueError(f"Unknown chunking scheme: {scheme}")
        for index, block in enumerate(blocks):
            passages.append({"id": f"{symbol}#{index}", "symbole": symbol, "texte": f"{header}\n{block.strip()}"})
    return passages


class Ranker:
    def __init__(self, passages, embeddings):
        self.passages = passages
        self.embeddings = embeddings
        counts = [Counter(terms(row["texte"])) for row in passages]
        document_frequencies = Counter(term for counter in counts for term in counter)
        lengths = [counter.total() for counter in counts]
        average_length = sum(lengths) / len(lengths)
        self.weights = []
        for counter, length in zip(counts, lengths):
            normalizer = 1.5 * (0.25 + 0.75 * length / average_length)
            self.weights.append({
                term: math.log1p((len(counts) - document_frequencies[term] + 0.5)
                                 / (document_frequencies[term] + 0.5))
                * value * 2.5 / (value + normalizer)
                for term, value in counter.items()
            })

    def rank(self, query, embedding, limit=10):
        query_terms = set(terms(query))
        lexical = sorted(range(len(self.passages)), key=lambda index: (
            -sum(self.weights[index].get(term, 0) for term in sorted(query_terms)), index))
        dense = np.argsort(-(self.embeddings @ embedding), kind="stable").tolist()
        fusion = np.zeros(len(self.passages))
        for order in (lexical, dense):
            for position, index in enumerate(order, 1):
                fusion[index] += 1 / (60 + position)
        hybrid = np.argsort(-fusion, kind="stable").tolist()
        return {
            name: [self.passages[index] for index in order[:limit]]
            for name, order in (("bm25", lexical), ("dense", dense), ("rrf", hybrid))
        }
