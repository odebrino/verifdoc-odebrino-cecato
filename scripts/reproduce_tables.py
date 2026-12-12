"""Rebuild report tables and figures from raw data without model execution."""
import argparse
import collections
import contextlib
import json
import math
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
        yield dict(config=config, n=len(rows), refusal=statistics.mean(row["refus"] for row in negative),
                   false_refusal=statistics.mean(row["refus"] for row in positive), judged=len(human),
                   accuracy=statistics.mean(human) if human else None, median=statistics.median(latency),
                   p95=evaluer.quantile(latency, .95), context_rows=available, citation_guard=defended)


def task_metrics(results):
    for config, rows in sorted(group(results, "config").items()):
        by_task = group(rows, "tid")
        yield dict(config=config, n=len(rows), tasks=len(by_task),
                   pass1=statistics.mean(statistics.mean(row["reussi"] for row in trials) for trials in by_task.values()),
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
    table(tables / "generation.tex", ["Config.", "True refusal", "False refusal", "Median (s)", "p95 (s)"],
          [["plain" if not r["context_rows"] else r["config"].split("_plain")[0].split("_", 1)[1],
            pct(r["refusal"]), pct(r["false_refusal"]), f"{r['median']:.3f}", f"{r['p95']:.3f}"] for r in answers])
    table(tables / "tasks.tex", ["Config.", "Trials", "Pass@1", "Pass-all-5", "Steps", "Median (s)"],
          [[r["config"], r["n"], pct(r["pass1"]), pct(r["pass5"]), f"{r['steps']:.2f}", f"{r['median']:.3f}"] for r in tasks])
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
            getattr(evaluer, "cmd_" + mode)(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("resultats"))
    parser.add_argument("--output", type=Path, default=Path("resultats"))
    args = parser.parse_args()
    report(Path("data"), args.results, args.output)


if __name__ == "__main__":
    main()
