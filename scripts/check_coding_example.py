"""Verify the documented reading_std example in the isolated runtime."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verifdoc.sandbox import execute_python


ASSERTIONS = """from uncertainties import ufloat
assert reading_std(2.0) == 0.0
assert reading_std(ufloat(2.0, 0.1)) == 0.1
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path, nargs="+", help="JSON outputs from the README coding example")
    args = parser.parse_args()
    failed = False
    for path in args.candidates:
        candidate = json.loads(path.read_text())
        code = candidate.get("code")
        if not isinstance(code, str) or not code.strip():
            print(f"{path}: no candidate function")
            failed = True
            continue
        result = execute_python(code, ASSERTIONS)
        print(f"{path}: {result['status']}")
        if result["output"]:
            print(result["output"])
        failed |= result["status"] != "ok"
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
