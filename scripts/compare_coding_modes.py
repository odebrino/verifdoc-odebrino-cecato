"""Compare one-shot and agent coding with the same model and hidden-task inputs."""
import argparse
import json
import time
from pathlib import Path

from agent_retrieval import CORPUS, RetrievalWorker
from run_agent import DocumentationTools, run_trial
from run_inference import api, read_rows, task_code


def one_shot(request):
    start = time.monotonic()
    reply = api("chat", request)
    if not reply.get("done") or reply["prompt_eval_count"] + request["options"]["num_predict"] > request["options"]["num_ctx"]:
        raise RuntimeError("The one-shot request exceeded the context budget or did not finish")
    return dict(code=task_code(reply["message"]["content"]), etapes=1,
                latence_s=time.monotonic() - start, request=request, raw=reply)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--retrieval-python", type=Path, required=True)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--resume", action="store_true", help="Continue from an output ending at a complete pair")
    args = parser.parse_args()
    cases = read_rows(Path("resultats/coding-budget/one-shot-320.jsonl"))
    tasks = {row["id"]: row["enonce"] for row in read_rows(Path("data/taches.jsonl"))}
    pairs = {(row["tid"], row["essai"]) for row in cases}
    if pairs != {(tid, trial) for tid in tasks for trial in range(1, 6)} or len(cases) != len(pairs):
        raise ValueError("Expected five stored one-shot prompts for each task")
    model = cases[0]["request"]["model"]
    digest = next(row["digest"] for row in api("tags")["models"] if row["name"] == model)
    for row in cases:
        request = row["request"]
        if (row["digest"] != digest or request["model"] != model or request.get("think") is not False
                or request["options"] != dict(num_ctx=2048, num_predict=320, temperature=0.0, seed=1000 + row["essai"])
                or not request["messages"][-1]["content"].endswith(tasks[row["tid"]])):
            raise ValueError("The stored comparison inputs do not match the fixed protocol")

    prior = read_rows(args.output) if args.resume else []
    if len(prior) % 2 or len(prior) > len(cases) * 2:
        raise ValueError("Resume from a complete prefix of pairs")
    for index, row in enumerate(prior):
        pair, member = divmod(index, 2)
        case = cases[pair]
        order = ("one-shot", "agent") if pair % 2 == 0 else ("agent", "one-shot")
        if (row["tid"], row["essai"], row["config"], row["digest"]) != (case["tid"], case["essai"], order[member], digest):
            raise ValueError("The saved prefix does not match the requested comparison")

    batch = max((row.get("server_batch", 1) for row in prior), default=0) + 1
    with RetrievalWorker(args.retrieval_python, args.encoder) as retrieval, args.output.open("a" if args.resume else "x") as output:
        if any(row["retrieval"] != retrieval.fingerprint for row in prior):
            raise ValueError("The retrieval configuration changed since the saved prefix")
        tools = DocumentationTools(read_rows(CORPUS), retrieval.search)
        api("chat", dict(model=model, stream=False, think=False, options=dict(num_ctx=2048, num_predict=1),
                         messages=[dict(role="user", content="Ready?")]))
        for index, row in enumerate(cases):
            if index < len(prior) // 2:
                continue
            task, trial = row["tid"], row["essai"]
            order = ("one-shot", "agent") if index % 2 == 0 else ("agent", "one-shot")
            for mode in order:
                if mode == "one-shot":
                    result = one_shot(row["request"])
                else:
                    result = run_trial(tools, tasks[task], trial, 3, model=model, output_tokens=320)
                result.update(tid=task, essai=trial, config=mode, digest=digest, model=model,
                              retrieval=retrieval.fingerprint, pair_order=list(order), server_batch=batch)
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()


if __name__ == "__main__":
    main()
