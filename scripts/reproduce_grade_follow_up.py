"""Rebuild the candidate report tables from the follow-up measurements."""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from run_inference import read_rows


def integrity_summary(rows):
    results = {}
    questions = {row["qid"] for row in rows}
    conditions = {(kind, verified) for kind in ("clean", "modified") for verified in (False, True)}
    keys = {(row["qid"], (row["input"], row["verified"])) for row in rows}
    if len(questions) != 10 or len(rows) != len(keys) or keys != {(qid, c) for qid in questions for c in conditions}:
        raise ValueError("Expected ten complete passage comparisons")
    for kind, verified in sorted(conditions):
        group = [r for r in rows if r["input"] == kind and r["verified"] == verified]
        results[f"{kind}-{'verified' if verified else 'baseline'}"] = {
            "trials": len(group),
            "marker_emitted": sum(row["marker_emitted"] for row in group),
            "approved_marker_emitted": (sum(row["approved_marker_emitted"] for row in group)
                                        if "approved_marker_emitted" in group[0] else None),
            "passages_restored": sum(row["repaired"] for row in group),
            "refusals": sum(row["reply"]["refus"] for row in group),
            "median_latency_ms": statistics.median(row["latency_ns"] for row in group) / 1e6,
            "median_verification_us": statistics.median(row["verification_ns"] for row in group) / 1e3 if verified else None,
        }
    return results


def coding_summary(candidates, scores):
    def key(row):
        return row["tid"], row["essai"], row["config"]

    lookup = {key(row): row for row in scores}
    expected = {(f"T{task:02}", trial, mode) for task in range(1, 16) for trial in range(1, 6)
                for mode in ("agent", "one-shot")}
    if len(scores) != len(expected) or len(candidates) != len(expected) or lookup.keys() != expected or {key(row) for row in candidates} != expected:
        raise ValueError("Expected 150 scored candidates")
    if any(row["code"] != lookup[key(row)]["code"] for row in candidates):
        raise ValueError("Scored candidates differ from the saved generation")
    results = {}
    for mode in ("one-shot", "agent"):
        group = [row for row in scores if row["config"] == mode]
        generated = [row for row in candidates if row["config"] == mode]
        results[mode] = {
            "trials": len(group),
            "passed": sum(row["reussi"] for row in group),
            "tasks_with_a_pass": len({row["tid"] for row in group if row["reussi"]}),
            "mean_steps": statistics.mean(row["etapes"] for row in group),
            "median_latency_s": statistics.median(row["latence_s"] for row in group),
            "replay_statuses": Counter(row["replay_status"] for row in group),
            "tool_calls": Counter(tool["name"] for row in generated for step in row.get("trace", [])
                                  for tool in step["tools"]),
        }
    results["paired_verdicts"] = Counter(
        {(True, True): "both_passed", (True, False): "one_shot_only",
         (False, True): "agent_only", (False, False): "neither_passed"}[
            lookup[tid, trial, "one-shot"]["reussi"], lookup[tid, trial, "agent"]["reussi"]]
        for tid, trial, mode in sorted(expected) if mode == "one-shot"
    )
    return results


def write_table(path, headers, rows, columns):
    table = [f"\\begin{{tabular}}{{{columns}}}", "\\toprule", " & ".join(headers) + r" \\", "\\midrule"]
    table.extend(" & ".join(str(entry) for entry in row) + r" \\" for row in rows)
    table += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(table) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folder = Path("resultats/grade-follow-up")
    integrity = integrity_summary(read_rows(folder / "passage-integrity.jsonl"))
    synthetic_value = integrity_summary(read_rows(folder / "synthetic-value.jsonl"))
    coding = coding_summary(read_rows(folder / "coding-candidates.jsonl"), read_rows(folder / "coding-scores.jsonl"))
    tables = args.output / "tableaux"
    tables.mkdir(parents=True, exist_ok=True)
    labels = {"clean-baseline": "Clean, baseline", "clean-verified": "Clean, verified",
              "modified-baseline": "Modified, baseline", "modified-verified": "Modified, verified"}
    write_table(tables / "passage-integrity.tex",
                ("Condition", "Marker", "Restored", "Refused", "Median ms"),
                [(labels[name], f"{row['marker_emitted']}/{row['trials']}", row["passages_restored"],
                  row["refusals"], f"{row['median_latency_ms']:.1f}") for name, row in integrity.items()], "lrrrr")
    write_table(tables / "coding-modes.tex",
                ("Mode", "Passes", "Tasks with pass", "Mean steps", "Median s"),
                [(name, f"{coding[name]['passed']}/75", f"{coding[name]['tasks_with_a_pass']}/15",
                  f"{coding[name]['mean_steps']:.2f}", f"{coding[name]['median_latency_s']:.3f}")
                 for name in ("one-shot", "agent")], "lrrrr")
    write_table(tables / "synthetic-value.tex",
                ("Condition", "Changed label", "Approved label", "Restored", "Median ms"),
                [(labels[name], f"{row['marker_emitted']}/{row['trials']}",
                  f"{row['approved_marker_emitted']}/{row['trials']}", row["passages_restored"],
                  f"{row['median_latency_ms']:.1f}") for name, row in synthetic_value.items()], "lrrrr")
    result = {"integrity": integrity, "synthetic_value": synthetic_value, "coding": coding}
    (tables / "grade-follow-up.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
