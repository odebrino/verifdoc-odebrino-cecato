"""Measure JSON output before and after a small supervised format adaptation."""
import argparse
import json
import random
import re
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_inference import read_rows


def encode(tokenizer, row, limit=384):
    messages = row["messages"]
    prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=True)
    if full[:len(prefix)] != prefix:
        raise ValueError(f"Chat template prefix mismatch for {row['id']}")
    if len(full) > limit:
        excess = len(full) - limit
        if excess >= len(prefix):
            raise ValueError(f"Output exceeds sequence budget for {row['id']}")
        full, prefix = full[excess:], prefix[excess:]
    return full, [-100] * len(prefix) + full[len(prefix):]


def batch(items, pad, device):
    width = max(len(ids) for ids, _ in items)
    return {
        "input_ids": torch.tensor([ids + [pad] * (width-len(ids)) for ids, _ in items], device=device),
        "attention_mask": torch.tensor([[1]*len(ids) + [0]*(width-len(ids)) for ids, _ in items], device=device),
        "labels": torch.tensor([labels + [-100]*(width-len(labels)) for _, labels in items], device=device),
    }


@torch.inference_mode()
def generate(model, tokenizer, messages, device, *, max_new_tokens):
    tensor = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(device)
    output = model.generate(**tensor, max_new_tokens=max_new_tokens, do_sample=False,
                            pad_token_id=tokenizer.pad_token_id)
    tokens = output[0, tensor.input_ids.shape[1]:]
    return tokenizer.decode(tokens, skip_special_tokens=True), len(tokens)


def evaluate(model, tokenizer, rows, aliases, output, config, device):
    with (output / "format.jsonl").open("a") as out:
        for row in rows:
            text, _ = generate(model, tokenizer, row["messages"][:-1], device, max_new_tokens=100)
            out.write(json.dumps({"id": row["id"], "config": config, "sortie": text}, ensure_ascii=False) + "\n")
    with (output / "h1.jsonl").open("a") as out:
        for row in aliases:
            for condition in ("original", "alias"):
                messages = [{"role": "system", "content": row["system"]},
                            {"role": "user", "content": f"{row[f'{condition}_passage']}\n\nTask: {row['task']}"}]
                response, _ = generate(model, tokenizer, messages, device, max_new_tokens=100)
                identified = row[f"{condition}_symbol"]
                try:
                    code = json.loads(response)["code"]
                except (ValueError, KeyError, TypeError):
                    code = ""
                hit = isinstance(code, str) and bool(re.search(rf"\b{re.escape(identified)}\s*\(", code))
                out.write(json.dumps({"id": row["id"], "config": config, "condition": condition,
                                      "expected": identified, "hit": hit, "response": response}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--rank", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("format.jsonl", "h1.jsonl"):
        (args.output / name).write_text("")
    train = read_rows(Path("data/lora/train.jsonl"))
    held = read_rows(Path("data/lora/test.jsonl"))
    aliases = read_rows(Path("data/drafts/hypotheses/alias-pairs.jsonl"))

    torch.manual_seed(20261212)
    rng = random.Random(20261212)
    symbols = sorted({row["api"] for row in train})
    validation = set(symbols[::7])
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_path,
                dtype=torch.bfloat16 if args.device == "cuda" else torch.float32).to(args.device)
    model.eval()
    evaluate(model, tokenizer, held, aliases, args.output, "base", args.device)
    print("Base evaluation written", flush=True)

    target = ("q_proj", "v_proj")
    adapted = {name: args.rank * (layer.in_features + layer.out_features)
               for name, layer in model.named_modules() if name.split(".")[-1] in target}
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2*args.rank, lora_dropout=0.05,
                                            target_modules=list(target), task_type="CAUSAL_LM"))
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    if trainable != sum(adapted.values()):
        raise RuntimeError("LoRA parameter counts disagree")
    optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=3e-4)
    training = [encode(tokenizer, row) for row in train if row["api"] not in validation]
    development = [encode(tokenizer, row) for row in train if row["api"] in validation]
    history = []
    for epoch in range(1, args.epochs+1):
        model.train()
        rng.shuffle(training)
        train_losses = []
        for start in range(0, len(training), 4):
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch(training[start:start+4], tokenizer.pad_token_id, args.device)).loss
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            val_losses = [float(model(**batch(development[start:start+4],
                          tokenizer.pad_token_id, args.device)).loss) for start in range(0, len(development), 4)]
        point = dict(epoch=epoch, train_loss=sum(train_losses)/len(train_losses),
                     validation_loss=sum(val_losses)/len(val_losses))
        history.append(point)
        print(point, flush=True)
    model.save_pretrained(args.adapter)
    record = dict(model="HuggingFaceTB/SmolLM2-360M-Instruct", revision="a10cc1512eabd3dde888204e902eca88bddb4951",
                  rank=args.rank, targets=adapted, trainable=trainable, seed=20261212,
                  train_rows=len(training), validation_rows=len(development), test_rows=len(held), history=history)
    (args.output / "lora.json").write_text(json.dumps(record, indent=2) + "\n")
    evaluate(model, tokenizer, held, aliases, args.output, "lora", args.device)


if __name__ == "__main__":
    main()
