"""Run agent-written Python in a separate process.

This is NOT a security sandbox: the code runs as you, with your file permissions and network.
What protects you is that (1) it exists only in local mode, (2) the agent must ask before every
run unless you turn on auto-approve, and (3) the code you approve is shown in full. The separate
process adds a timeout, an output cap, and an environment without your API keys.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from app.config import settings

MAX_OUTPUT = 12_000
_KEEP_ENV = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "APPDATA",
             "LOCALAPPDATA", "LANG", "LC_ALL", "PATHEXT", "COMSPEC", "NUMBER_OF_PROCESSORS", "VIRTUAL_ENV")

PRELUDE = '''import json as _json, sys as _sys
try:
    import matplotlib as _mpl
    _mpl.use("Agg")
except ImportError:
    pass
import numpy as np
import pandas as pd
_TABLES = _json.loads(open("_tables.json", encoding="utf-8").read())
tables = list(_TABLES)
def load(name):
    """Return a dataset as a pandas DataFrame."""
    if name not in _TABLES:
        raise KeyError(f"Unknown dataset {name!r}. Available: {tables}")
    return pd.read_parquet(_TABLES[name])
exec(compile(open("code.py", encoding="utf-8").read(), "code.py", "exec"))
if "matplotlib.pyplot" in _sys.modules:
    _plt = _sys.modules["matplotlib.pyplot"]
    for _n in _plt.get_fignums():
        _plt.figure(_n).savefig(f"figure_{_n}.png", dpi=130, bbox_inches="tight")
'''


def _kill_tree(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, stdin=subprocess.DEVNULL)
    else:
        import signal
        os.killpg(proc.pid, signal.SIGKILL)


def run(code: str, tables: dict[str, Path], timeout: float | None = None) -> dict:
    timeout = timeout or settings.python_timeout_seconds
    folder = settings.workspace_dir / f"python_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    folder.mkdir(parents=True)
    (folder / "code.py").write_text(code, encoding="utf-8")
    (folder / "_tables.json").write_text(json.dumps({n: str(p) for n, p in tables.items()}), encoding="utf-8")
    (folder / "_run.py").write_text(PRELUDE, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k.upper() in _KEEP_ENV} | {"PYTHONIOENCODING": "utf-8"}
    extra = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    start = time.perf_counter()
    # stdin must not be inherited: under the stdio MCP server it is the protocol channel.
    with open(folder / "_out.txt", "wb") as out:
        proc = subprocess.Popen([sys.executable, "_run.py"], cwd=folder, env=env, stdout=out,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **extra)
        try:
            proc.wait(timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            proc.wait()
            timed_out = True
    with open(folder / "_out.txt", "rb") as f:
        text = f.read(MAX_OUTPUT + 1).decode("utf-8", "replace")
    if len(text) > MAX_OUTPUT:
        text = text[:MAX_OUTPUT] + "\n… output truncated"
    if proc.returncode and not timed_out and not text.strip():
        text = (f"Python stopped with exit code {proc.returncode} ({proc.returncode & 0xFFFFFFFF:#x}) and printed nothing. "
                "The computer may be out of memory.")
    if timed_out:
        text += f"\nStopped: the code ran longer than {timeout:.0f} seconds."
    for name in ("_run.py", "_tables.json", "_out.txt"):
        (folder / name).unlink(missing_ok=True)
    files = [p.relative_to(settings.workspace_dir).as_posix() for p in sorted(folder.rglob("*"))
             if p.is_file() and p.name != "code.py"]
    return {"ok": proc.returncode == 0 and not timed_out, "output": text.strip(), "files": files[:20],
            "folder": folder.name, "seconds": round(time.perf_counter() - start, 2)}
