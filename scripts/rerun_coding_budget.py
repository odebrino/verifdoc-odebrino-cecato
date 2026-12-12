"""Repeat saved one-shot coding requests with a different output cap."""
import argparse
import json
import time
from pathlib import Path

from run_inference import api, read_rows, task_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--task", action="append", help="Limit the repeat to specified task IDs")
    args = parser.parse_args()
    rows = read_rows(args.baseline)
    if args.task:
        rows = [row for row in rows if row["tid"] in args.task]
        if {row["tid"] for row in rows} != set(args.task):
            parser.error("Every task ID must occur in the baseline")
    if not rows or args.budget < 1:
        parser.error("Provide saved coding requests and a positive output cap")

    tags = {item["name"]: item["digest"] for item in api("tags")["models"]}
    for row in rows:
        request = row["request"]
        if tags.get(request["model"]) != row["digest"]:
            parser.error(f"The current model digest differs for {request['model']}")
        if row["raw"]["prompt_eval_count"] + args.budget > request["options"]["num_ctx"]:
            parser.error(f"The prompt and output budget do not fit for {row['tid']}")

    with args.output.open("x") as output:
        for row in rows:
            request = row["request"]
            request["options"]["num_predict"] = args.budget
            start = time.monotonic()
            reply = api("chat", request)
            elapsed = time.monotonic() - start
            if not reply.get("done") or reply["prompt_eval_count"] + args.budget > request["options"]["num_ctx"]:
                raise RuntimeError(f"Incomplete response or insufficient output space for {row['tid']}")
            record = dict(config=f"{row['config']}_n{args.budget}", essai=row["essai"], tid=row["tid"],
                          request=request, digest=row["digest"], raw=reply, latence_s=elapsed,
                          code=task_code(reply["message"]["content"]), etapes=1)
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()


if __name__ == "__main__":
    main()
