"""Score saved code candidates using local, student-supplied assertions."""
import argparse
import ast
import json
import os
import secrets
import sys
import tempfile
from pathlib import Path

from run_inference import read_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verifdoc.sandbox import execute_python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    task_rows = read_rows(args.tasks)
    tasks = {r["id"]: r.get("tests", "") for r in task_rows}
    if not tasks or len(tasks) != len(task_rows):
        parser.error("Supply tasks with unique IDs.")
    candidates = read_rows(args.candidates)
    keys = {(r["tid"], r["config"], r["essai"]) for r in candidates}
    if not candidates or len(keys) != len(candidates):
        parser.error("Each candidate must have a unique task, configuration and trial.")
    missing = sorted({tid for tid, _, _ in keys if not tasks.get(tid, "").strip()})
    if missing:
        parser.error("Hidden assertions required for " + ", ".join(missing))
    for tid, _, _ in keys:
        if not any(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(tasks[tid]))):
            parser.error("No assertions for " + tid)
    # Check that the isolated runtime itself can import the project library.
    probe = execute_python("from uncertainties import ufloat\nprint(ufloat(2, 0.1).std_dev)")
    if probe != {"status":"ok", "output":"0.1\n"}:
        raise RuntimeError("Sandbox unavailable: " + str(probe))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            for r in candidates:
                # A fresh completion token distinguishes a completed assertion suite from early exit.
                token = secrets.token_hex(24)
                tests = tasks[r["tid"]] + "\nprint(" + repr(token) + ")"
                result = execute_python(r["code"], tests)
                passed = result["status"] == "ok" and result["output"].splitlines()[-1:] == [token]
                fields = {k:r[k] for k in ("tid","config","essai","code","etapes","latence_s")}
                fields.update(reussi=passed, bloque=result["status"]=="blocked",
                              replay_status=result["status"])
                out.write(json.dumps(fields, ensure_ascii=False) + "\n")
            out.flush()
            os.replace(temp, args.output)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
