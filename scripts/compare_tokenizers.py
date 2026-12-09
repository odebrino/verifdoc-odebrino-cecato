import argparse
import json
from pathlib import Path

import tokenizers
import transformers
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
CONTEXT_BUDGET = 2048
MODELS = {
    "qwen3": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", 40960),
    "smollm2": ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951", 8192),
}
PASSAGES = (
    "uncertainties.covariance_matrix",
    "uncertainties.correlated_values",
    "uncertainties.correlated_values_norm",
    "uncertainties.ufloat",
    "uncertainties.std_dev",
)
EXAMPLES = ("uncertainties.ufloat", "correlated_values_norm", "0.25 m²")


def read_jsonl(path):
    # Keep one text per input record.
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def measure(tokenizer, texts):
    # Count each text separately and use the same text sizes for both models.
    words = sum(len(text.split()) for text in texts)
    characters = sum(len(text) for text in texts)
    if not words:
        raise ValueError("Every sample category needs nonempty text")
    tokens = sum(len(tokenizer.encode(text, add_special_tokens=False)) for text in texts)
    return {
        "texts": len(texts),
        "words": words,
        "characters": characters,
        "tokens": tokens,
        "tokens_per_word": tokens / words,
        "tokens_per_character": tokens / characters,
    }


def main():
    # Read the shared corpus and the selected question sample.
    parser = argparse.ArgumentParser(description="Compare tokenization on the VérifDoc texts")
    parser.add_argument("--questions", type=Path, nargs="+", default=[Path("data/drafts/questions-rafael.jsonl")])
    parser.add_argument("--qwen3", type=Path, help="Use a local copy of the pinned Qwen3 tokenizer")
    parser.add_argument("--smollm2", type=Path, help="Use a local copy of the pinned SmolLM2 tokenizer")
    args = parser.parse_args()
    corpus = read_jsonl(ROOT / "data/corpus/uncertainties.jsonl")
    by_id = {entry["id"]: entry for entry in corpus}
    code = Path("data/examples/shared_calibration.py")
    groups = {
        "documentation": [entry["doc"] for entry in corpus],
        "questions": [entry["question"] for path in args.questions for entry in read_jsonl(ROOT / path)],
        "python_code": [(ROOT / code).read_text(encoding="utf-8")],
    }

    # Build one prompt for both models from the same five documentation entries.
    passages = [
        f"[{symbol}#0]\n{symbol}{by_id[symbol]['signature']}\n{by_id[symbol]['doc']}"
        for symbol in PASSAGES
    ]
    prompt = "\n\n".join([
        "Answer in English using the documentation below. Cite the passage IDs in square brackets. "
        "If the answer is unsupported, say so.",
        *passages,
        "Question: How do I reconstruct two uncertain readings from their nominal values and a covariance "
        "matrix, then find the standard deviation of their difference?",
    ])
    report = {
        "transformers_version": transformers.__version__,
        "tokenizers_version": tokenizers.__version__,
        "questions_file": str(args.questions[0]) if len(args.questions) == 1 else [str(p) for p in args.questions],
        "code_file": str(code),
        "rag_passage_ids": [f"{symbol}#0" for symbol in PASSAGES],
        "rag_prompt": prompt,
        "context_budget": CONTEXT_BUDGET,
        "models": {},
    }

    for label, (model, revision, context_limit) in MODELS.items():
        # Use the pinned tokenizer or its local copy. No model weights are needed.
        local_path = getattr(args, label)
        tokenizer = AutoTokenizer.from_pretrained(local_path or model, revision=revision)
        prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
        examples = []
        for text in EXAMPLES:
            ids = tokenizer.encode(text, add_special_tokens=False)
            examples.append({"text": text, "ids": ids, "pieces": tokenizer.convert_ids_to_tokens(ids)})
        report["models"][label] = {
            "model": model,
            "revision": revision,
            "model_context_limit": context_limit,
            "counts": {name: measure(tokenizer, texts) for name, texts in groups.items()},
            "examples": examples,
            "rag_prompt_tokens": prompt_tokens,
            "rag_budget_fraction": prompt_tokens / CONTEXT_BUDGET,
            "rag_budget_remaining": CONTEXT_BUDGET - prompt_tokens,
        }

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
