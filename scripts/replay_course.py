"""Run the supplied evaluator inside a disposable, offline Linux namespace."""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("resultats/taches.jsonl"))
    parser.add_argument("--report", type=Path, help="Write an English replay summary")
    args = parser.parse_args()
    bwrap = shutil.which("bwrap")
    if not bwrap or sys.platform != "linux" or not Path(sys.executable).resolve().is_relative_to("/usr/bin"):
        parser.error("Use Linux, Bubblewrap, and a virtual environment based on /usr/bin/python")
    root = Path(__file__).resolve().parents[1]
    command = [bwrap, "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent",
               "--cap-drop", "ALL", "--clearenv", "--setenv", "PATH", "/usr/bin",
               "--setenv", "HOME", "/tmp", "--setenv", "OPENBLAS_NUM_THREADS", "1",
               "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
               "--symlink", "usr/lib", "/lib64", "--dev", "/dev", "--tmpfs", "/tmp",
               "--ro-bind", str(root / "evaluer.py"), "/review/evaluer.py",
               "--ro-bind", str(root / "data/taches.jsonl"), "/review/tasks.jsonl",
               "--ro-bind", str(args.results.resolve()), "/review/scores.jsonl",
               "--ro-bind", sys.prefix, "/venv", "--chdir", "/review", "--remount-ro", "/",
               "--", "/usr/bin/prlimit", "--as=2147483648", "--cpu=120", "--fsize=2097152",
               "--", "/venv/bin/python", "-I", "evaluer.py", "taches", "tasks.jsonl", "scores.jsonl",
               "--rejouer", "--delai", "7", "--k", "5"]
    result = subprocess.run(command, check=True, timeout=900, stdout=subprocess.PIPE if args.report else None, text=True)
    if args.report:
        print(result.stdout, end="")
        match = re.search(r"(?m)^(\d+) désaccord", result.stdout)
        if not match:
            raise RuntimeError("The course evaluator returned no disagreement summary")
        table = [line for line in result.stdout.splitlines() if line.startswith("| ")]
        if len(table) < 3:
            raise RuntimeError("The course evaluator returned no task rows")
        table[0] = "| Configuration | Tasks | Trials | Pass@1 | Pass@5 | Pass-all-5 | Mean steps | Median (s) | Blocked |"
        args.report.write_text("# Official task replay in isolation\n\n" + "\n".join(table)
                               + f"\n\nDisagreements with stored verdicts: {match[1]}.\n")


if __name__ == "__main__":
    main()
