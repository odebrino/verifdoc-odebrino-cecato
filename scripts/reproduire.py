"""Recalculate the available course tables and the separate draft pilot tables."""
import argparse
import collections
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from run_inference import read_rows

ROOT = Path(__file__).resolve().parents[1]


def evaluate(command, *args):
    subprocess.run([sys.executable, str(ROOT / "evaluer.py"), command, *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rapide", action="store_true", help="Recalculate tables from recorded outputs")
    mode.add_argument("--complet", action="store_true", help="Repeat the available draft experiments into a new directory")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    pilots = ROOT / "resultats/pilote"
    inputs = sorted((ROOT / "data/drafts").glob("questions-*.jsonl"))
    if args.complet:
        if not args.output:
            parser.error("Pass --output for the new pilot recordings")
        subprocess.run([sys.executable, str(ROOT / "scripts/run_inference.py"), "questions",
                        args.output / "plain.jsonl", *inputs], check=True)
        tasks = ROOT / "data/drafts/taches-rafael.jsonl"
        for temperature in ("0", "0.4", "0.8", "1.2"):
            subprocess.run([sys.executable, str(ROOT / "scripts/run_inference.py"), "tasks",
                            args.output / "decoding.jsonl", tasks, "--temperature", temperature,
                            "--trials", "5"], check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/compare_quantization.py"),
                        tasks, args.output / "quantization.jsonl"], check=True)
        return
    with tempfile.TemporaryDirectory() as work:
        questions = Path(work) / "questions.jsonl"
        questions.write_text("".join(p.read_text() for p in inputs))
        if (pilots / "plain.jsonl").exists():
            print("Draft plain-generation pilot", flush=True)
            evaluate("generation", questions, pilots / "plain.jsonl", "--bib", "uncertainties")
    for filename in ("decoding.jsonl", "quantization.jsonl"):
        path = pilots / filename
        if not path.exists():
            continue
        groups = collections.defaultdict(list)
        for r in read_rows(path):
            groups[r["config"]].append(r)
        print(filename, " | configuration | attempts | median wall s | output tokens/s | loaded MiB | VRAM MiB")
        for config, rows in sorted(groups.items()):
            seconds = sum(r["raw"]["eval_duration"] for r in rows) / 1e9
            speed = sum(r["raw"]["eval_count"] for r in rows) / seconds
            print(f"{config} | {len(rows)} | {statistics.median(r['latence_s'] for r in rows):.3f} | "
                  f"{speed:.2f} | {max(r['loaded_bytes'] for r in rows)/2**20:.1f} | "
                  f"{max(r['vram_bytes'] for r in rows)/2**20:.1f}")
    # Missing final datasets stay visible in the official checker output.
    subprocess.run([sys.executable, str(ROOT / "verifier_depot.py"), str(ROOT)], check=False)


if __name__ == "__main__":
    main()
