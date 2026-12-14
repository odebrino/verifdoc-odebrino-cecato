import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M"
DEFAULT_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def select_device(requested: str) -> tuple[torch.device, torch.dtype]:
    if requested == "cpu":
        return torch.device("cpu"), torch.float32
    if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dtype
    return torch.device("cpu"), torch.float32


@torch.no_grad()
def score_token_sequence(
    model: AutoModelForCausalLM,
    token_ids: list[int],
    device: torch.device,
    max_length: int,
    stride: int,
) -> tuple[float, int]:
    """Score every predicted token after position 0 once using sliding context windows."""
    if stride >= max_length:
        raise ValueError("stride must be strictly smaller than max_length")
    total_len = len(token_ids)
    if total_len < 2:
        return 0.0, 0

    ids_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)
    total_logprob = 0.0
    total_tokens = 0
    prev_end_loc = 0

    for begin_loc in range(0, total_len, stride):
        end_loc = min(begin_loc + max_length, total_len)
        trg_len = end_loc - prev_end_loc
        if trg_len <= 0:
            break

        window = ids_tensor[:, begin_loc:end_loc]
        logits = model(window).logits
        shift_log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        shift_targets = window[:, 1:]
        token_log_probs = shift_log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)[0]

        scored = token_log_probs if prev_end_loc == 0 else token_log_probs[-trg_len:]
        total_logprob += float(scored.sum().item())
        total_tokens += int(scored.numel())

        prev_end_loc = end_loc
        if end_loc == total_len:
            break

    return total_logprob, total_tokens


@torch.no_grad()
def extract_three_token_example(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    text: str,
    device: torch.device,
) -> dict:
    """Record exact probabilities for 3 consecutive predicted tokens for manual verification."""
    token_ids = tokenizer.encode(text, add_special_tokens=False)[:16]
    if len(token_ids) < 4:
        raise ValueError("Need at least 4 tokens to inspect 3 predicted tokens")
    ids_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)
    logits = model(ids_tensor).logits
    shift_log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    shift_targets = ids_tensor[:, 1:]
    token_log_probs = shift_log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)[0]

    items = []
    for idx in range(3):
        target_id = token_ids[idx + 1]
        logprob = float(token_log_probs[idx].item())
        prob = math.exp(logprob)
        items.append({
            "step": idx + 1,
            "context_text": tokenizer.decode(token_ids[: idx + 1]),
            "token_id": target_id,
            "token_piece": tokenizer.convert_ids_to_tokens([target_id])[0],
            "prob": prob,
            "logprob_nat": logprob,
        })

    mean_nll = -sum(item["logprob_nat"] for item in items) / 3.0
    return {
        "source_preview": tokenizer.decode(token_ids[:4]),
        "tokens": items,
        "mean_nll_nats": mean_nll,
        "perplexity": math.exp(mean_nll),
    }


@torch.no_grad()
def score_continuation_logprob(
    model: AutoModelForCausalLM,
    full_ids: list[int],
    prefix_len: int,
    device: torch.device,
) -> tuple[float, int]:
    """Sum natural log-probabilities of tokens at indices [prefix_len, len(full_ids))."""
    if prefix_len < 1 or prefix_len >= len(full_ids):
        raise ValueError(f"Invalid prefix_len={prefix_len} for sequence length {len(full_ids)}")
    ids_tensor = torch.tensor([full_ids], dtype=torch.long, device=device)
    logits = model(ids_tensor).logits
    shift_log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    shift_targets = ids_tensor[:, 1:]
    token_log_probs = shift_log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)[0]
    continuation_scores = token_log_probs[prefix_len - 1 :]
    return float(continuation_scores.sum().item()), int(continuation_scores.numel())


def evaluate_api_pairs(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    model_name: str,
    pairs: list[dict],
    device: torch.device,
) -> list[dict]:
    records = []
    for pair in pairs:
        ctx_ids = tokenizer.encode(pair["contexte"], add_special_tokens=False)
        ids_true = tokenizer.encode(pair["contexte"] + pair["vrai"], add_special_tokens=False)
        ids_false = tokenizer.encode(pair["contexte"] + pair["faux"], add_special_tokens=False)

        prefix_len = 0
        for tok_c, tok_t, tok_f in zip(ctx_ids, ids_true, ids_false):
            if tok_c != tok_t or tok_c != tok_f:
                break
            prefix_len += 1
        prefix_len = min(prefix_len, len(ids_true) - 1, len(ids_false) - 1)

        lp_true, n_true = score_continuation_logprob(model, ids_true, prefix_len, device)
        lp_false, n_false = score_continuation_logprob(model, ids_false, prefix_len, device)

        records.append({
            "id": pair["id"],
            "modele": model_name,
            "paire": f"{pair['vrai']}/{pair['faux']}",
            "logprob_vrai": lp_true,
            "logprob_faux": lp_false,
            "nb_tokens_vrai": n_true,
            "nb_tokens_faux": n_false,
            "mean_logprob_vrai": lp_true / n_true,
            "mean_logprob_faux": lp_false / n_false,
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Lot 2 perplexity and API-name pairs")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--local-model", type=Path, help="Optional local path to model files")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--output", type=Path, default=ROOT / "resultats")
    parser.add_argument("--min-tokens", type=int, default=5000)
    args = parser.parse_args()

    device, dtype = select_device(args.device)
    model_source = str(args.local_model) if args.local_model else args.model
    load_kwargs = {"dtype": dtype}
    if not args.local_model:
        load_kwargs["revision"] = args.revision

    tokenizer = AutoTokenizer.from_pretrained(model_source, **({"revision": args.revision} if not args.local_model else {}))
    model = AutoModelForCausalLM.from_pretrained(model_source, **load_kwargs).to(device)
    model.eval()

    corpus_entries = read_jsonl(ROOT / "data/corpus/uncertainties.jsonl")
    python_text = (ROOT / "data/ppl/python_examples.py").read_text(encoding="utf-8")
    categories = {
        "docstrings": [entry["doc"] for entry in corpus_entries if entry.get("doc")],
        "python_code": [python_text],
        "english_prose": [(ROOT / "data/ppl/english_prose.txt").read_text(encoding="utf-8")],
        "french_prose": [(ROOT / "data/ppl/french_prose.txt").read_text(encoding="utf-8")],
    }

    ppl_records = []
    category_summary = {}
    for category, texts in categories.items():
        cat_logprob = 0.0
        cat_tokens = 0
        for idx, text in enumerate(texts):
            ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
            lp, n_tok = score_token_sequence(model, ids, device, args.max_length, args.stride)
            if n_tok == 0:
                continue
            cat_logprob += lp
            cat_tokens += n_tok
            ppl_records.append({
                "modele": args.model,
                "categorie": category,
                "fragment": idx,
                "nb_tokens": n_tok,
                "somme_logprob": lp,
            })

        if cat_tokens < args.min_tokens:
            raise SystemExit(f"Category '{category}' scored only {cat_tokens} tokens (< {args.min_tokens})")
        nll = -cat_logprob / cat_tokens
        category_summary[category] = {
            "nb_tokens": cat_tokens,
            "somme_logprob": cat_logprob,
            "nll": nll,
            "perplexity": math.exp(nll),
        }

    pairs = read_jsonl(ROOT / "data/paires_api.jsonl")
    vf_records = evaluate_api_pairs(model, tokenizer, args.model, pairs, device)

    three_tok = extract_three_token_example(
        model,
        tokenizer,
        (ROOT / "data/examples/shared_calibration.py").read_text(encoding="utf-8"),
        device,
    )

    write_jsonl(args.output / "ppl.jsonl", ppl_records)
    write_jsonl(args.output / "vrai_faux.jsonl", vf_records)

    three_tok_path = args.output / "perplexite_3tokens.json"
    three_tok_path.parent.mkdir(parents=True, exist_ok=True)
    three_tok_path.write_text(json.dumps(three_tok, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    raw_pref = sum(1 for r in vf_records if r["logprob_vrai"] > r["logprob_faux"]) / len(vf_records)
    norm_pref = sum(1 for r in vf_records if r["mean_logprob_vrai"] > r["mean_logprob_faux"]) / len(vf_records)

    summary = {
        "model": args.model,
        "revision": args.revision,
        "device": str(device),
        "dtype": str(dtype),
        "max_length": args.max_length,
        "stride": args.stride,
        "categories": category_summary,
        "api_pairs": {
            "count": len(vf_records),
            "raw_true_preferred_rate": raw_pref,
            "length_normalized_true_preferred_rate": norm_pref,
        },
        "three_token_check": three_tok,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
