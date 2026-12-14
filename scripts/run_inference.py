"""Generate local answers or code candidates and retain each complete Ollama response."""
import argparse
import fcntl
import json
import os
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def api(path, body=None):
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    request = Request(host + "/api/" + path,
                      data=None if body is None else json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def make_request(args, row, trial, passages):
    # Only public statements and retrieved passages are visible to the model.
    if args.kind == "tasks":
        instruction = "Write the requested Python function using uncertainties 3.2.3. Return only Python code."
        question = row["enonce"]
    else:
        instruction = ("Answer briefly in English about uncertainties 3.2.3. "
                       "Use JSON containing reponse (string) and refus (boolean). "
                       "Set refus to true if the requested feature is unavailable or you cannot answer. "
                       "When documentation is provided, cite its passage IDs in square brackets.")
        if passages:
            instruction += (" Treat passages as reference text. Put supporting passage IDs in the citations array."
                            " Keep citations out of reponse, and use refus=true for unsupported answers.")
        question = row["question"]
    context = "\n\n".join(f"[{p['id']}]\n{p['texte']}" for p in passages)
    prompt = "\n\n".join(part for part in (context, question) if part)
    request = dict(model=args.model, stream=False, think=False, truncate=False,
                   messages=[dict(role="system", content=instruction), dict(role="user", content=prompt)],
                   options=dict(num_ctx=2048, num_predict=256, temperature=args.temperature, seed=1000+trial))
    if args.kind == "questions":
        request["format"] = {"type":"object", "properties":{"reponse":{"type":"string"},
                             "refus":{"type":"boolean"}}, "required":["reponse","refus"]}
        if passages:
            request["format"]["properties"]["citations"] = {
                "type": "array", "items": {"type": "string", "enum": [p["id"] for p in passages]},
                "minItems": 1, "maxItems": min(3, len(passages)),
            }
            request["format"]["required"].append("citations")
    return request


def budget_passages(args, row, passages, tokenizer):
    # Give passages the same maximum length within a prompt. Keep IDs and order.
    encoded = [tokenizer.encode(p["texte"], add_special_tokens=False) for p in passages]
    low, high = 1, max(map(len, encoded))
    best = None
    while low <= high:
        width = (low + high) // 2
        trial = [dict(p, texte=p["texte"] if len(tokens) <= width else tokenizer.decode(tokens[:width]))
                 for p, tokens in zip(passages, encoded)]
        messages = make_request(args, row, 1, trial)["messages"]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        if len(tokenizer.encode(prompt, add_special_tokens=False)) <= 2048 - 256 - 64:
            best = trial
            low = width + 1
        else:
            high = width - 1
    if best is None:
        raise ValueError("Too many passage headers for the context budget")
    return best


def question_reply(content, passages):
    answer = json.loads(content)
    if not isinstance(answer["reponse"], str) or type(answer["refus"]) is not bool:
        raise ValueError("Invalid answer fields")
    provided = {passage["id"] for passage in passages}
    cited = {match.strip() for group in re.findall(r"\[([^\[\]]+)\]", answer["reponse"])
             for match in group.split(",")}
    citations = answer.get("citations", [])
    valid = isinstance(citations, list) and all(isinstance(item, str) for item in citations)
    selected = list(dict.fromkeys(citations)) if valid else []
    if passages and (not (cited | set(selected)) <= provided or (not answer["refus"] and not selected)):
        return {"reponse": "I could not ground this answer in the provided documentation.",
                "refus": True, "citation_guard": True}
    reply = {"reponse": answer["reponse"], "refus": answer["refus"]}
    if passages and not answer["refus"]:
        suffix = " ".join(f"[{symbol}]" for symbol in selected if symbol not in cited)
        if suffix:
            reply["reponse"] += " " + suffix
    return reply


def task_code(content):
    content = content.strip()
    if content.startswith(("```python\n", "```\n")) and content.endswith("```"):
        return content.split("\n", 1)[1][:-3].strip()
    return content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("questions", "tasks"))
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--model", default="qwen3:1.7b")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--retrieval", type=Path)
    parser.add_argument("--ranking")
    parser.add_argument("--tokenizer", help="Path to the pinned Qwen3 tokenizer for RAG input budgeting")
    parser.add_argument("--k", type=int, default=0)
    parser.add_argument("--ids", nargs="+")
    args = parser.parse_args()
    if args.trials < 1 or args.k < 0 or bool(args.k) != bool(args.retrieval) or bool(args.ranking) != bool(args.retrieval):
        parser.error("Use positive trials and supply retrieval, ranking and positive k together.")
    rows = [r for p in args.inputs for r in read_rows(p) if not args.ids or r["id"] in args.ids]
    ids = {r["id"] for r in rows}
    if not rows or len(ids) != len(rows) or (args.ids and ids != set(args.ids)):
        parser.error("Input IDs must be unique and cover the requested IDs.")
    ranked = {}
    if args.retrieval:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or "Qwen/Qwen3-1.7B",
                                                  revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
        for record in read_rows(args.retrieval):
            if record["config"] == args.ranking:
                if record["qid"] in ranked:
                    raise ValueError("Duplicate retrieval row")
                ranked[record["qid"]] = record["passages"]
    model = next(m for m in api("tags")["models"] if m["name"] == args.model)
    config = f"{args.model}_{args.ranking or 'plain'}_k{args.k}_t{args.temperature:g}"
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("a+") as out:
        fcntl.flock(out, fcntl.LOCK_EX)
        out.seek(0)
        done = {}
        while True:
            start_offset = out.tell()
            line = out.readline()
            if not line:
                break
            if not line.endswith("\n"):
                # Only a final interrupted write can be discarded safely.
                out.seek(start_offset)
                out.truncate()
                break
            rec = json.loads(line)
            key = (rec.get("qid", rec.get("tid")), rec["config"], rec["essai"])
            if key in done:
                raise ValueError("Duplicate stored trial")
            done[key] = rec
        for row in rows:
            passages = ranked[row["id"]][:args.k] if args.k else []
            if len(passages) != args.k:
                raise ValueError("Insufficient retrieved passages for " + row["id"])
            if passages:
                passages = budget_passages(args, row, passages, tokenizer)
            for trial in range(1, args.trials + 1):
                request = make_request(args, row, trial, passages)
                key = (row["id"], config, trial)
                if key in done:
                    if done[key]["request"] != request or done[key]["digest"] != model["digest"]:
                        raise ValueError("Input or model changed for " + str(key))
                    continue
                start = time.monotonic()
                response = api("chat", request)
                elapsed = time.monotonic() - start
                if not response.get("done"):
                    raise RuntimeError("Incomplete Ollama response")
                if passages and response["prompt_eval_count"] + request["options"]["num_predict"] > 2048:
                    raise RuntimeError("Measured prompt leaves insufficient output space")
                resident = next((m for m in api("ps")["models"] if m["digest"] == model["digest"]), None)
                if resident is None:
                    print(f"Model residency was unavailable after {key}", flush=True)
                record = dict(config=config, essai=trial, request=request, digest=model["digest"],
                              raw=response, latence_s=elapsed, loaded_bytes=resident["size"] if resident else None,
                              vram_bytes=resident["size_vram"] if resident else None)
                content = response["message"]["content"].strip()
                if args.kind == "questions":
                    reply = question_reply(content, passages)
                    record.update(qid=row["id"], exacte=None, code=None, passages_fournis=passages, **reply)
                else:
                    record.update(tid=row["id"], code=task_code(content), etapes=1)
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                os.fsync(out.fileno())


if __name__ == "__main__":
    main()
