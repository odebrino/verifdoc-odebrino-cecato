"""Run small Python calculations inside a fresh Linux Bubblewrap namespace."""
import ast
import importlib.util
import os
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ALLOWED_IMPORTS = {"math", "statistics", "numpy", "uncertainties"}
OUTPUT_LIMIT = 8192
SOURCE_LIMIT = 65536


def policy_error(code):
    if len(code.encode()) > SOURCE_LIMIT:
        return "source limit"
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError) as error:
        return str(error)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [item.name for item in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                return "relative import"
            modules = [node.module or ""]
        else:
            continue
        if any(module.split(".")[0] not in ALLOWED_IMPORTS for module in modules):
            return "import outside the allowed modules"
    return None


def command(script):
    # Mount the system runtime read-only. User files and host devices are absent.
    bwrap = shutil.which("bwrap")
    limiter = shutil.which("prlimit")
    if not bwrap or not limiter or sys.platform != "linux":
        raise RuntimeError("Linux, Bubblewrap and prlimit are required")
    python = Path(sys.executable).resolve()
    if not python.is_relative_to("/usr/bin"):
        raise RuntimeError("Use a virtual environment based on /usr/bin/python")
    library = Path("/usr/lib")
    args = [bwrap, "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent",
            "--cap-drop", "ALL", "--clearenv", "--setenv", "OPENBLAS_NUM_THREADS", "1",
            "--setenv", "LANG", "C.UTF-8", "--ro-bind", str(library), "/usr/lib",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib", "/lib64",
            "--ro-bind", str(python), "/bin/python", "--ro-bind", limiter, "/bin/prlimit",
            "--dev", "/dev", "--size", "8388608", "--tmpfs", "/tmp",
            "--ro-bind", str(script), "/input/program.py", "--chdir", "/tmp"]
    # Add only the pinned package when it lives outside the system installation.
    package = importlib.util.find_spec("uncertainties")
    if not package or not package.origin:
        raise RuntimeError("Install the project's uncertainties dependency")
    args += ["--ro-bind", str(Path(package.origin).parent), "/packages/uncertainties"]
    return args + ["--remount-ro", "/", "--", "/bin/prlimit", "--as=805306368",
                   "--cpu=3", "--fsize=1048576", "--nofile=48", "--nproc=1", "--core=0",
                   "--", "/bin/python", "-I", "-B", "-c",
                   "import runpy,sys; sys.path.insert(0,'/packages'); runpy.run_path('/input/program.py',run_name='__main__')"]


def execute_python(code, tests="", timeout=5.0):
    """Return bounded output and a status. Optional trusted assertions are local."""
    error = policy_error(code)
    if error:
        return {"status": "blocked", "output": error}
    with tempfile.TemporaryDirectory() as work:
        script = Path(work) / "program.py"
        script.write_text(code + "\n" + tests + "\n", encoding="utf-8")
        args = command(script)
        # Bound both wall time and captured stdout/stderr while the process runs.
        with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, start_new_session=True,
                              env={"PATH": "/usr/bin"}) as process, selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            deadline = time.monotonic() + timeout
            output = bytearray()
            status = "timeout"
            try:
                while time.monotonic() < deadline:
                    if not selector.select(max(0, deadline - time.monotonic())):
                        break
                    chunk = os.read(process.stdout.fileno(), OUTPUT_LIMIT + 1 - len(output))
                    if not chunk:
                        try:
                            code_status = process.wait(timeout=max(0.001, deadline-time.monotonic()))
                        except subprocess.TimeoutExpired:
                            break
                        status = "ok" if code_status == 0 else "error"
                        break
                    output.extend(chunk)
                    if len(output) > OUTPUT_LIMIT:
                        status = "output_limit"
                        break
            finally:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                process.wait()
            return {"status": status, "output": output[:OUTPUT_LIMIT].decode(errors="replace")}


def executer_python(code):
    return execute_python(code)
