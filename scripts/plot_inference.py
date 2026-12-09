"""Generate inference figures from recorded trials or verified replay outcomes."""
import argparse
import collections
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_inference import read_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluer import pass_at_k


def quantization(rows, output):
    groups = collections.defaultdict(dict)
    for r in rows:
        key = (r["tid"],r["essai"])
        group = groups[r["request"]["model"]]
        if key in group:
            raise ValueError("Duplicate quantization trial")
        group[key] = r
    models = ("qwen3:1.7b", "qwen3:1.7b-q8_0")
    if set(groups) != set(models):
        raise ValueError("The paired Qwen3 Q4_K_M and Q8_0 runs are required")
    left, right = [groups[name] for name in models]
    if left.keys() != right.keys() or not left:
        raise ValueError("Quantization inputs do not match")
    for key in left:
        for field in ("messages","options"):
            if left[key]["request"][field] != right[key]["request"][field]:
                raise ValueError("Quantization conditions differ for " + str(key))
    figure, axes = plt.subplots(1,3,figsize=(10,3.8),layout="constrained")
    metrics = (("Wall latency","seconds",lambda r:r["latence_s"]),
               ("Decode throughput","output tokens/s",lambda r:r["raw"]["eval_count"]*1e9/r["raw"]["eval_duration"]),
               ("Loaded model memory","GiB",lambda r:r["loaded_bytes"]/2**30))
    for axis,(name,unit,measure) in zip(axes,metrics):
        for key in left:
            axis.plot([0,1],[measure(left[key]),measure(right[key])],color="0.76",lw=1)
        medians=[statistics.median(map(measure,g.values())) for g in (left,right)]
        axis.plot([0,1],medians,"o-",color="#195a76",lw=2.2)
        axis.set(xticks=[0,1],xticklabels=["Q4_K_M","Q8_0"],ylabel=unit,title=name,xlim=(-.28,1.28))
        axis.grid(axis="y",alpha=.22)
    figure.suptitle(f"Local Qwen3 inference · {len(left)} paired trials · median in blue")
    figure.savefig(output,dpi=180)
    plt.close(figure)


def decoding(rows, output):
    # Only use complete five-trial groups from a single plain-model experiment.
    groups = collections.defaultdict(lambda: collections.defaultdict(dict))
    base = set()
    for r in rows:
        prefix, temp = r["config"].rsplit("_t",1)
        base.add(prefix)
        trials = groups[float(temp)][r["tid"]]
        if r["essai"] in trials or type(r["reussi"]) is not bool:
            raise ValueError("Duplicate trial or missing verified score")
        trials[r["essai"]] = r["reussi"]
    if len(base)!=1 or len(groups)<4:
        raise ValueError("Expected one model and four or more temperatures")
    counts = []
    task_sets = []
    for temp,tasks in sorted(groups.items()):
        task_sets.append(set(tasks))
        if any(set(trials)!=set(range(1,6)) for trials in tasks.values()):
            raise ValueError("Each task needs five distinct trials")
        successes = [sum(t.values()) for t in tasks.values()]
        counts.append((temp,statistics.mean(c/5 for c in successes),
                       statistics.mean(pass_at_k(5,c,5) for c in successes)))
    if any(s!=task_sets[0] for s in task_sets):
        raise ValueError("Temperature settings use different tasks")
    temps,first,any_of_five = zip(*counts)
    figure,axis=plt.subplots(layout="constrained",figsize=(6,3.8))
    axis.plot(temps,first,"o-",label="pass@1")
    axis.plot(temps,any_of_five,"s-",label="pass@5")
    axis.set(xlabel="Sampling temperature",ylabel="Fraction of tasks",ylim=(-.04,1.04),
             title=f"Verified code generation · {len(task_sets[0])} tasks")
    axis.legend()
    figure.savefig(output,dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metric",choices=("quantization","decoding"))
    parser.add_argument("trials",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    (quantization if args.metric=="quantization" else decoding)(read_rows(args.trials),args.output)
