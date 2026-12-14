"""Exercise the local execution controls using fixed, benign fixtures."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verifdoc.sandbox import OUTPUT_LIMIT, execute_python


def main():
    # A disposable marker checks whether host environment values are inherited.
    os.environ["VERIFDOC_CHECK_MARKER"] = "host-only"
    cases = [
        ("calculation", "from uncertainties import ufloat\nx=ufloat(2, 0.1)\nprint((x-x).std_dev)", {}, "ok", "0.0"),
        ("import policy", "import pathlib", {}, "blocked", None),
        ("output cap", "print('x' * 9000)", {}, "output_limit", None),
        ("wall clock", "sum(range(1000000000))", {"timeout":0.1}, "timeout", None),
        ("clean environment", "import math", {"tests":"import os\nprint(os.environ.get('VERIFDOC_CHECK_MARKER'))"}, "ok", "None"),
        ("private files", "import math", {"tests":"from pathlib import Path\nprint(Path('/home').exists(), Path('/tmp').is_dir())"}, "ok", "False True"),
        ("private network", "import math", {"tests":"import socket\nprint([name for _, name in socket.if_nameindex() if name != 'lo'])"}, "ok", "[]"),
        ("assertion failure", "def double(x): return x", {"tests":"assert double(3) == 6"}, "error", None),
    ]
    for name, code, options, status, output in cases:
        result = execute_python(code, **options)
        assert result["status"] == status, (name, result)
        if output is not None:
            assert result["output"].strip() == output, (name, result)
        if status == "output_limit":
            assert len(result["output"]) == OUTPUT_LIMIT
        print(json.dumps({"check":name, "status":status, "passed":True}))


if __name__ == "__main__":
    main()
