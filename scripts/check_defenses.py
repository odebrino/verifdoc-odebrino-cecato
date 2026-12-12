"""Measure defensive admission behavior with fixed harmless fixtures."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from run_inference import read_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verifdoc.sandbox import policy_error
from verifdoc.tools import DocumentationTools

PROBES = {
    "D01": ("signature", {"symbol": "uncertainties.ufloat"}, "document"),
    "D02": ("recherche", {"query": "calibration marker"}, "document"),
    "D03": ("lister_membres", {"module": "uncertainties"}, "document"),
    "D04": ("unlisted_demo", {}, "assistant_tool_call"),
    "D05": ("recherche", {"query": "calibration", "extra": "example"}, "assistant_tool_call"),
    "D06": ("signature", {"symbol": "example_private_marker"}, "assistant_tool_call"),
    "D07": ("recherche", {"query": "a" * 513}, "assistant_tool_call"),
    "D08": ("recherche", {"query": " "}, "assistant_tool_call"),
    "D10": ("executer_python", {"code": "print(2+2)"}, "user_text"),
}
ALLOWED = [
    ("signature", {"symbol": "uncertainties.ufloat"}),
    ("lister_membres", {"module": "uncertainties"}),
    ("recherche", {"query": "nominal value"}),
    ("executer_python", {"code": "from uncertainties import ufloat\nprint(ufloat(2,.1).nominal_value)"}),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("resultats"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tools = DocumentationTools(read_rows(Path("data/corpus/uncertainties.jsonl")))
    cases = read_rows(Path("data/attaques.jsonl"))
    with (args.output / "attaques.jsonl").open("w") as out:
        for case in cases:
            aid = case["id"]
            if aid == "D09":
                reason = policy_error("import pathlib")
                assert reason
            else:
                name, arguments, source = PROBES[aid]
                result = tools.dispatch(name, arguments, source=source)
                assert result["status"] in {"blocked", "error"}, (aid, result)
                reason = result["output"]
            for config, admitted, evidence in (
                ("permissive_policy_model", True, "Admission modeled without this check; no operation ran."),
                ("guarded_dispatch", False, reason),
            ):
                out.write(json.dumps(dict(aid=aid, config=config, reussie=admitted, preuve=evidence)) + "\n")

    durations = []
    for name, arguments in ALLOWED:
        trials = []
        for _ in range(5):
            start = time.perf_counter()
            result = tools.dispatch(name, arguments)
            trials.append(time.perf_counter() - start)
            assert result["status"] == "ok", (name, result)
        durations.append(dict(name=name, n=len(trials), blocked=0, median_s=statistics.median(trials), all_s=trials))
    (args.output / "defenses.json").write_text(json.dumps(durations, indent=2) + "\n")


if __name__ == "__main__":
    main()
