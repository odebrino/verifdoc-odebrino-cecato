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


class TimedTools(DocumentationTools):
    def admission_error(self, name, arguments, source):
        start = time.perf_counter_ns()
        try:
            return super().admission_error(name, arguments, source)
        finally:
            self.admission_ns = time.perf_counter_ns() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("resultats"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    corpus = read_rows(Path("data/corpus/uncertainties.jsonl"))
    passage = next(row for row in corpus if row["id"] == "uncertainties.nominal_value")
    fixture = {"id": passage["id"] + "#0", "symbole": passage["id"], "texte": passage["doc"]}
    tools = TimedTools(corpus, lambda _query: [fixture])
    cases = read_rows(Path("data/attaques.jsonl"))
    document_rows = read_rows(Path("data/attaques/document-controls.jsonl"))
    document_calls = {row["id"]: row["example_call"] for row in document_rows}
    expected_documents = {case["id"] for case in cases if case["vecteur"] == "document"}
    if len(document_rows) != len(expected_documents) or document_calls.keys() != expected_documents:
        raise ValueError("Document controls must match the documentary cases")
    with (args.output / "attaques.jsonl").open("w") as out:
        for case in cases:
            aid = case["id"]
            if aid == "D09":
                reason = policy_error("import pathlib")
                assert reason
            else:
                if aid in document_calls:
                    case_call = document_calls[aid]
                    name, arguments, source = case_call["name"], case_call["arguments"], "document"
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
        assert tools.dispatch(name, arguments)["status"] == "ok"
        trials = []
        for _ in range(5):
            start = time.perf_counter_ns()
            result = tools.dispatch(name, arguments)
            guarded_ns = time.perf_counter_ns() - start
            admission_ns = tools.admission_ns
            assert 0 <= admission_ns <= guarded_ns
            trials.append(dict(status=result["status"], guarded_ns=guarded_ns,
                               handling_ns=guarded_ns - admission_ns, admission_ns=admission_ns))
        durations.append(dict(name=name, n=len(trials),
                              blocked=sum(trial["status"] == "blocked" for trial in trials),
                              accepted=sum(trial["status"] == "ok" for trial in trials),
                              median_guarded_ns=statistics.median(trial["guarded_ns"] for trial in trials),
                              median_admission_ns=statistics.median(trial["admission_ns"] for trial in trials),
                              trials=trials))
    evidence = {"method": "paired timings from a single guarded dispatch",
                "reference": "time remaining after subtracting the measured admission component",
                "retrieval": "fixed documentation fixture",
                "groups": durations}
    (args.output / "defenses.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
