"""Rebuild report tables and figures from raw data without model execution."""
import argparse
import collections
import contextlib
import json
import math
import re
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_inference import decoding, quantization
from run_inference import read_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluer


def tex(value):
    translations = {"_": r"\_", "%": r"\%", "#": r"\#", "&": r"\&", "$": r"\$"}
    return "".join(translations.get(char, char) for char in str(value))


def table(path, headings, rows):
    with path.open("w") as out:
        out.write("\\begin{tabular}{l" + "r" * (len(headings)-1) + "}\n\\toprule\n")
        for index, row in enumerate([headings, *rows]):
            out.write(" & ".join(map(tex, row)) + r" \\" + "\n")
            if index == 0:
                out.write("\\midrule\n")
        out.write("\\bottomrule\n\\end{tabular}\n")


def pct(number):
    return f"{100 * number:.1f}%"


def group(items, key):
    grouped = collections.defaultdict(list)
    for row in items:
        grouped[row[key]].append(row)
    return grouped


def retrieval_metrics(questions, rankings):
    groups = collections.defaultdict(list)
    for row in rankings:
        question = questions[row["qid"]]
        proofs = question["preuves"]
        if not proofs:
            continue
        rank = next((index for index, passage in enumerate(row["passages"], 1)
                     if any(evaluer.est_pertinent(passage, proof) for proof in proofs)), None)
        groups[row["config"], "all"].append(rank)
        groups[row["config"], question["type"]].append(rank)
    for (config, kind), ranks in sorted(groups.items()):
        yield dict(config=config, kind=kind, n=len(ranks),
                   recall_1=statistics.mean(r == 1 for r in ranks),
                   recall_5=statistics.mean(r is not None and r <= 5 for r in ranks),
                   mrr=statistics.mean(1/r if r else 0 for r in ranks))


def generation_metrics(questions, results):
    for config, rows in sorted(group(results, "config").items()):
        negative = [row for row in rows if not questions[row["qid"]]["preuves"]]
        positive = [row for row in rows if questions[row["qid"]]["preuves"]]
        human = [row["exacte"] for row in rows if type(row.get("exacte")) is bool]
        available = sum(bool(row["passages_fournis"]) for row in rows)
        defended = sum(bool(row.get("citation_guard")) for row in rows)
        latency = [row["latence_s"] for row in rows]
        citations = []
        symbols = []
        for row in rows:
            cited = re.findall(r"\[([^\[\]]+)\]", row["reponse"])
            provided = {p["id"] for p in row["passages_fournis"]}
            citations.extend(item.strip() in provided for group_text in cited for item in group_text.split(","))
            text = row["reponse"] + "\n" + (row.get("code") or "")
            question_symbols = set(evaluer.symboles_cites(questions[row["qid"]]["question"], "uncertainties"))
            symbols.extend(evaluer.symbole_existe(symbol)
                           for symbol in evaluer.symboles_cites(text, "uncertainties")
                           if symbol not in question_symbols)
        yield dict(config=config, n=len(rows), refusal=statistics.mean(row["refus"] for row in negative),
                   false_refusal=statistics.mean(row["refus"] for row in positive), judged=len(human),
                   accuracy=statistics.mean(human) if human else None, median=statistics.median(latency),
                   valid_citations=sum(citations), citations=len(citations),
                   valid_symbols=sum(symbols), symbols=len(symbols),
                   p95=evaluer.quantile(latency, .95), context_rows=available, citation_guard=defended)


def task_metrics(results):
    for config, rows in sorted(group(results, "config").items()):
        by_task = group(rows, "tid")
        call_counts = collections.Counter(
            call["name"] for row in rows for step in row.get("trace", []) for call in step["tools"]
        )
        yield dict(config=config, n=len(rows), tasks=len(by_task), tool_calls=dict(sorted(call_counts.items())),
                   pass1=statistics.mean(statistics.mean(row["reussi"] for row in trials) for trials in by_task.values()),
                   pass_at_5=statistics.mean(
                       evaluer.pass_at_k(len(trials), sum(row["reussi"] for row in trials), 5)
                       for trials in by_task.values()),
                   pass5=statistics.mean(all(row["reussi"] for row in trials) for trials in by_task.values()),
                   steps=statistics.mean(row["etapes"] for row in rows),
                   median=statistics.median(row["latence_s"] for row in rows), blocked=sum(row["bloque"] for row in rows))


def chart(x, series, labels, xlabel, ylabel, title, path):
    figure, axis = plt.subplots(layout="constrained", figsize=(5.4, 3.2))
    for label, y in zip(labels, series, strict=True):
        axis.plot(x, y, "o-", label=label)
    axis.set(xlabel=xlabel, ylabel=ylabel, title=title, xticks=x)
    axis.grid(alpha=.22)
    axis.legend()
    figure.savefig(path, dpi=175)
    plt.close(figure)


def format_budget_table(data, results, table_path):
    targets = {row["id"]: json.loads(row["messages"][-1]["content"])
               for row in read_rows(data / "lora/test.jsonl")}
    comparisons = (("Baseline CUDA", 100, results / "format.jsonl"),
                   ("CPU", 128, results / "format-budget/cpu.jsonl"),
                   ("CUDA", 128, results / "format-budget/cuda.jsonl"))
    metrics = []
    for label, budget, source in comparisons:
        counts = {}
        for condition, rows in group(read_rows(source), "config").items():
            if len(rows) != len(targets) or {row["id"] for row in rows} != targets.keys():
                raise ValueError(f"{label} {condition}: expected exactly one output per held-out item")
            valid = exact = 0
            for row in rows:
                if row.get("budget", budget) != budget:
                    raise ValueError(f"{label} {row['id']}: wrong generation budget")
                try:
                    reply = json.loads(row["sortie"])
                except json.JSONDecodeError:
                    continue
                if (isinstance(reply, dict) and isinstance(reply.get("reponse"), str)
                        and isinstance(reply.get("code"), str) and isinstance(reply.get("symboles"), list)
                        and all(isinstance(symbol, str) for symbol in reply["symboles"])):
                    valid += 1
                    exact += reply == targets[row["id"]]
            counts[condition] = valid, exact
        n = len(targets)
        metrics.append([label, budget, f"{counts['base'][0]}/{n}", f"{counts['lora'][0]}/{n}",
                        f"{counts['lora'][1]}/{n}"])
    table(table_path, ["Run", "New tokens", "Base JSON", "LoRA JSON", "Exact LoRA target"], metrics)


def coding_budget_table(data, results, table_path):
    task_ids = {row["id"] for row in read_rows(data / "taches.jsonl")}
    expected = {(tid, trial) for tid in task_ids for trial in range(1, 6)}
    baselines = {}
    metrics = []
    for budget in (256, 320):
        rows = read_rows(results / f"coding-budget/one-shot-{budget}.jsonl")
        if len(rows) != len(expected) or {(r["tid"], r["essai"]) for r in rows} != expected:
            raise ValueError(f"{budget} tokens: incomplete coding trial matrix")
        for row in rows:
            request = row["request"]
            options = request["options"]
            if options["num_predict"] != budget:
                raise ValueError(f"{row['tid']}: wrong coding output cap")
            key = row["tid"], row["essai"]
            comparison = row["digest"], dict(request, options=dict(options, num_predict=256))
            if budget == 256:
                baselines[key] = comparison
            elif baselines[key] != comparison:
                raise ValueError(f"{row['tid']}: coding input or model changed")
        passes = [row for row in rows if row["reussi"]]
        truncated = sum(row["raw"]["done_reason"] == "length" for row in rows)
        metrics.append([budget, f"{len(passes)}/{len(rows)}", f"{truncated}/{len(rows)}",
                        f"{len({row['tid'] for row in passes})}/{len(task_ids)}"])
    table(table_path, ["New tokens", "Passing trials", "Length stops", "Tasks with a pass"], metrics)


def report(data, results, output):
    tables, figures = output / "tableaux", output / "figures"
    for path in (tables, figures):
        path.mkdir(parents=True, exist_ok=True)
    questions = {row["id"]: row for row in read_rows(data / "questions.jsonl")}
    retrieval = list(retrieval_metrics(questions, read_rows(results / "recherche.jsonl")))
    answers = list(generation_metrics(questions, read_rows(results / "generation.jsonl")))
    tasks = list(task_metrics(read_rows(results / "taches.jsonl")))
    decoded = read_rows(results / "decoding.jsonl")
    quantized = read_rows(results / "quantization.jsonl")
    logits = read_rows(results / "ppl.jsonl")
    lora = json.loads((results / "lora.json").read_text())
    cuts = [(row["config"].split("_k")[1].split("_t")[0], row) for row in answers if row["context_rows"]]
    cuts.sort(key=lambda pair: int(pair[0]))
    table(tables / "retrieval.tex", ["Ranker", "Recall@1", "Recall@5", "MRR"],
          [[r["config"], pct(r["recall_1"]), pct(r["recall_5"]), f"{r['mrr']:.3f}"]
           for r in retrieval if r["kind"] == "all"])
    kinds = {"comparaison": "Comparison", "defaut": "Default", "exception": "Exception",
             "parametre": "Parameter", "reformulation": "Paraphrase"}
    retrieval_lookup = {(row["config"], row["kind"]): row for row in retrieval}
    configurations = sorted({row["config"] for row in retrieval})
    def recall_cell(row):
        return f"{row['recall_1']:.2f}/{row['recall_5']:.2f}/{row['mrr']:.2f}" if row else "n/a"

    table(tables / "retrieval-by-type.tex", ["Ranker", *kinds.values()],
          [[config, *(recall_cell(retrieval_lookup.get((config, kind))) for kind in kinds)]
           for config in configurations])
    tokenizer = json.loads((results / "tokenisation.json").read_text())
    table(tables / "tokenization.tex", ["Tokenizer", "Text", "Tokens/word", "Tokens/character"],
          [[model, kind.replace("_", " "), f"{stats['tokens_per_word']:.3f}",
            f"{stats['tokens_per_character']:.3f}"]
           for model, record in tokenizer["models"].items() for kind, stats in record["counts"].items()])

    def generation_label(row):
        return "Plain" if not row["context_rows"] else f"RAG k={row['config'].split('_k')[1].split('_t')[0]}"

    table(tables / "generation.tex", ["Config.", "True refusal", "False refusal", "Median (s)", "p95 (s)"],
          [[generation_label(r), pct(r["refusal"]), pct(r["false_refusal"]), f"{r['median']:.3f}",
            f"{r['p95']:.3f}"] for r in answers])
    table(tables / "generation-evidence.tex", ["Config.", "Citations", "New symbols", "Human grades", "Accuracy"],
          [[generation_label(r), f"{r['valid_citations']}/{r['citations']}",
            f"{r['valid_symbols']}/{r['symbols']}", f"{r['judged']}/{r['n']}",
            pct(r["accuracy"]) if r["accuracy"] is not None else "Pending"] for r in answers])
    table(tables / "tasks.tex", ["Config.", "Trials", "Pass@1", "Pass@5", "Pass-all-5", "Steps", "Median (s)"],
          [[r["config"], r["n"], pct(r["pass1"]), pct(r["pass_at_5"]), pct(r["pass5"]),
            f"{r['steps']:.2f}", f"{r['median']:.3f}"] for r in tasks])
    table(tables / "agent-tools.tex", ["Tool", "Calls"],
          list(next(r["tool_calls"] for r in tasks if r["config"] == "agent").items()))
    agent_follow_up = results / "agent-self-check"
    if agent_follow_up.is_dir():
        comparisons = []
        for label, name in (("Baseline rerun", "baseline"), ("Public-input prompt", "public-input")):
            rows = read_rows(agent_follow_up / f"{name}.jsonl")
            metrics, = task_metrics(rows)
            comparisons.append([label, f"{sum(row['reussi'] for row in rows)}/{metrics['n']}",
                                metrics["tool_calls"].get("executer_python", 0)])
        table(tables / "agent-self-check.tex", ["Fresh condition", "Passing trials", "Python calls"], comparisons)
    defenses = json.loads((results / "defenses.json").read_text())
    admission = group(read_rows(results / "attaques.jsonl"), "config")
    guarded = admission["guarded_dispatch"]
    permissive = admission["permissive_policy_model"]
    fixtures = {row["id"] for row in read_rows(data / "attaques.jsonl")}
    if not fixtures or any(len(rows) != len(fixtures) or {row["aid"] for row in rows} != fixtures
                           for rows in (guarded, permissive)):
        raise ValueError("Defensive admission needs one outcome per fixture in both conditions")
    accepted = sum(row["accepted"] for row in defenses["groups"])
    legitimate = sum(row["n"] for row in defenses["groups"])
    table(tables / "defense-admission.tex", ["Condition", "Admitted / tested", "Evidence"],
          [["Guarded policy fixtures", f"{sum(row['reussie'] for row in guarded)}/{len(guarded)}", "Observed"],
           ["Permissive policy fixtures", f"{sum(row['reussie'] for row in permissive)}/{len(permissive)}", "Modeled"],
           ["Guarded legitimate calls", f"{accepted}/{legitimate}", "Observed"]])
    table(tables / "defense-cost.tex", ["Operation", "Accepted", "Blocked", "Guarded (ms)", "Admission (us)"],
          [[r["name"], r["accepted"], r["blocked"], f"{r['median_guarded_ns']/1e6:.4f}",
            f"{r['median_admission_ns']/1e3:.2f}"] for r in defenses["groups"]])
    table(tables / "ppl.tex", ["Category", "Predicted tokens", "Perplexity"],
          [[name, sum(r["nb_tokens"] for r in rows),
            f"{math.exp(-sum(r['somme_logprob'] for r in rows)/sum(r['nb_tokens'] for r in rows)):.3f}"]
           for name, rows in sorted(group(logits, "categorie").items())])
    if not any(row["loaded_bytes"] is None for row in quantized):
        table(tables / "quantization.tex", ["Variant", "Tok/s", "Loaded MiB", "Median (s)", "Pass@1"],
              [[name, f"{sum(row['raw']['eval_count'] for row in rows)*1e9/sum(row['raw']['eval_duration'] for row in rows):.2f}",
                f"{max(row['loaded_bytes'] for row in rows)/2**20:.1f}",
                f"{statistics.median(row['latence_s'] for row in rows):.3f}", pct(statistics.mean(row["reussi"] for row in rows))]
               for name, rows in sorted(group(quantized, "config").items())])
        quantization(quantized, figures / "quantization.png")
    decoding(decoded, figures / "temperature.png")
    history = lora["history"]
    chart([r["epoch"] for r in history],
          ([r["train_loss"] for r in history], [r["validation_loss"] for r in history]),
          ("Train", "Validation"), "Epoch", "Mean batch loss (nats/token)", "LoRA format training", figures / "lora.png")
    if (results / "format-budget").is_dir():
        format_budget_table(data, results, tables / "format-budget.tex")
    if (results / "coding-budget").is_dir():
        coding_budget_table(data, results, tables / "coding-budget.tex")
    type_diagnostic = results / "h2.jsonl"
    if type_diagnostic.is_file():
        table(tables / "typed-diagnostic.tex", ["Case", "Target", "Dense rank", "Reranked"],
              [[row["id"], row["target"].removeprefix("uncertainties."),
                *(next((rank for rank, symbol in enumerate(row[key], 1)
                        if symbol == row["target"]), "Absent") for key in ("ranking", "after"))]
               for row in read_rows(type_diagnostic)])
    chart([int(k) for k, _ in cuts],
          ([r["refusal"] for _, r in cuts], [r["false_refusal"] for _, r in cuts]),
          ("Correct refusal", "False refusal"), "Provided passages", "Fraction of relevant questions",
          "Passage-count sweep", figures / "passages.png")
    errors = read_rows(results / "erreurs.jsonl") if (results / "erreurs.jsonl").exists() else []
    keyed = {(r["tid"], r["config"], r["essai"]): r for r in decoded}
    for error in errors:
        if keyed[error["tid"], error["config"], error["essai"]]["reussi"]:
            raise ValueError(f"Recorded error unexpectedly passed: {error['tid']}")
    with (tables / "errors.tex").open("w") as out:
        for error in errors:
            out.write(r"\item[\texttt{" + tex(error["tid"]) + r"}] \emph{"
                      + tex(error["category"]) + "}. " + tex(error["observation"]) + " "
                      + tex(error["correction"]) + "\n")
    summary = dict(retrieval=retrieval, generation=answers, agent=tasks)
    (tables / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for mode, args in (
        ("ppl", SimpleNamespace(resultats=str(results / "ppl.jsonl"), vrai_faux=str(results / "vrai_faux.jsonl"))),
        ("format", SimpleNamespace(resultats=str(results / "format.jsonl"), bib="uncertainties")),
        ("recherche", SimpleNamespace(questions=str(data / "questions.jsonl"), resultats=str(results / "recherche.jsonl"))),
        ("generation", SimpleNamespace(questions=str(data / "questions.jsonl"), resultats=str(results / "generation.jsonl"), bib="uncertainties")),
        ("taches", SimpleNamespace(taches=str(data / "taches.jsonl"), resultats=str(results / "taches.jsonl"), rejouer=False, k=5)),
        ("attaques", SimpleNamespace(attaques=str(data / "attaques.jsonl"), resultats=str(results / "attaques.jsonl"))),
    ):
        with (tables / f"{mode}.md").open("w") as out, contextlib.redirect_stdout(out):
            if mode == "attaques":
                print("# Defensive admission fixtures")
                print()
                print("The evaluator heading below is generic. The permissive outcome is modeled,")
                print("and the guarded result is observed on fixed harmless admission fixtures.")
                print("These figures do not measure live adversarial success.")
                print()
            getattr(evaluer, "cmd_" + mode)(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("resultats"))
    parser.add_argument("--output", type=Path, default=Path("resultats"))
    args = parser.parse_args()
    report(Path("data"), args.results, args.output)


if __name__ == "__main__":
    main()
