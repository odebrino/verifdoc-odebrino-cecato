"""Re-evaluate held-out format replies with frozen base and adapter weights."""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_inference import read_rows
from train_format import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--budget", type=int, action="append", required=True)
    parser.add_argument("--case", action="append", help="Limit the run to the specified held-out item IDs")
    parser.add_argument("--adapter-only", action="store_true", help="Skip the base condition for a spot-check")
    args = parser.parse_args()
    if any(budget < 1 for budget in args.budget) or len(set(args.budget)) != len(args.budget):
        parser.error("Provide unique positive output budgets")
    held = read_rows(Path("data/lora/test.jsonl"))
    if args.case:
        held = [row for row in held if row["id"] in args.case]
        if {row["id"] for row in held} != set(args.case):
            parser.error("Every case must be a held-out item ID")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=dtype).to(args.device).eval()
    conditions = ("lora",) if args.adapter_only else ("base", "lora")
    with args.output.open("x") as output:
        for condition in conditions:
            if condition == "lora":
                model = PeftModel.from_pretrained(model, args.adapter).eval()
            for budget in args.budget:
                for row in held:
                    reply, count = generate(model, tokenizer, row["messages"][:-1], args.device,
                                            max_new_tokens=budget)
                    record = dict(config=condition, id=row["id"], budget=budget, generated_tokens=count, sortie=reply)
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    output.flush()


if __name__ == "__main__":
    main()
