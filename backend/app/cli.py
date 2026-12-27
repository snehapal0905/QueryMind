"""The `querymind` command.

    querymind serve [--folder PATH]      web app + API + MCP over HTTP, on this computer only
    querymind mcp [--folder PATH]        MCP server over stdio, for desktop AI apps
    querymind connect claude-desktop     add QueryMind to an AI app's settings (or print them)
    querymind report FILE                write a complete analysis of a file as one HTML page
    querymind chat [FILE ...]            talk to the agent in the terminal
    querymind doctor                     check what is installed and what is missing
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path


def _local(args) -> None:
    """Must run before anything imports app.config, which reads the environment once."""
    os.environ["QUERYMIND_LOCAL"] = "1"
    folders = [str(Path(f).expanduser().resolve()) for f in getattr(args, "folder", None) or []]
    for f in folders:
        if not Path(f).is_dir():
            sys.exit(f"Not a folder: {f}")
    if folders:
        os.environ["QUERYMIND_FOLDERS"] = os.pathsep.join(folders)


def serve(args) -> None:
    _local(args)
    import threading
    import webbrowser

    import uvicorn

    from app.main import STATIC_DIR, app
    url = f"http://localhost:{args.port}"
    print(f"QueryMind: {url}\nMCP:       {url}/mcp\nStop with Ctrl+C.")
    if not (STATIC_DIR / "index.html").is_file():
        print("The web pages are not built. Run `npm ci && npm run build` in frontend/. The API and MCP work without them.")
    elif not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


def mcp(args) -> None:
    _local(args)
    # Apps give a server about a minute to answer; loading PyTorch alone can take longer.
    # Set EMBEDDING_BACKEND=sentence-transformers to prefer better search over a fast first reply.
    os.environ.setdefault("EMBEDDING_BACKEND", "hashing")
    # stdout is the protocol channel: anything a library prints must go to stderr instead.
    # The SDK takes the real stdout from sys.stdout.buffer, so only print() is redirected.
    import builtins
    import functools
    builtins.print = functools.partial(print, file=sys.stderr)
    from app.mcp_server import build
    build(allow_execute=args.allow_execute).run()


def _launch(args) -> tuple[str, list[str]]:
    exe = shutil.which("querymind")
    command, start = (exe, ["mcp"]) if exe else (sys.executable, ["-m", "app.cli", "mcp"])
    for f in args.folder or []:
        start += ["--folder", str(Path(f).expanduser().resolve())]
    return command, start


def _desktop_config() -> Path:
    if sys.platform == "win32":
        return Path(os.environ["APPDATA"]) / "Claude" / "claude_desktop_config.json"
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/Claude/claude_desktop_config.json"
    return Path.home() / ".config/Claude/claude_desktop_config.json"


def connect(args) -> None:
    command, start = _launch(args)
    entry = {"command": command, "args": start}
    if command == sys.executable:  # not on PATH: tell Python where the package is
        entry["env"] = {"PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    if args.client == "claude-desktop":
        path = args.config or _desktop_config()
        try:
            text = path.read_text(encoding="utf-8-sig") if path.is_file() else ""
            config = json.loads(text) if text.strip() else {}
        except json.JSONDecodeError as exc:
            sys.exit(f"{path} is not valid JSON ({exc}). Nothing was changed.")
        if not isinstance(config, dict) or not isinstance(config.get("mcpServers", {}), dict):
            sys.exit(f"{path} has an unexpected structure. Nothing was changed.")
        config.setdefault("mcpServers", {})["querymind"] = entry
        path.parent.mkdir(parents=True, exist_ok=True)
        if text:
            backup = path.with_suffix(f".backup-{datetime.now():%Y%m%d%H%M%S}.json")
            shutil.copyfile(path, backup)
            print(f"Backup of your previous settings: {backup}")
        path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        print(f"Added QueryMind to {path}\nQuit and reopen Claude Desktop to use it.")
    elif args.client == "claude-code":
        print("Run this:\n")
        env = "".join(f' -e {k}="{v}"' for k, v in entry.get("env", {}).items())
        print(f'claude mcp add querymind{env} -- "{command}" ' + " ".join(f'"{a}"' if " " in a else a for a in start))
    elif args.client == "vscode":
        print("Put this in .vscode/mcp.json:\n")
        print(json.dumps({"servers": {"querymind": {"type": "stdio", **entry}}}, indent=2))
    else:  # Cursor and most other clients
        print("Add this to the app's MCP settings (Cursor: ~/.cursor/mcp.json):\n")
        print(json.dumps({"mcpServers": {"querymind": entry}}, indent=2))


def chat(args) -> None:
    _local(args)
    from app.agents import autopilot
    from app.database import SessionLocal, init_db
    from app.database.models import AgentSession
    from app.llm import chat as llm_chat
    from app.services import datasets, documents
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    init_db()
    db = SessionLocal()
    for f in args.files:
        path = Path(f).expanduser()
        if not path.is_file():
            sys.exit(f"File not found: {path}")
        if path.suffix.lower() in documents.EXTENSIONS:
            print(f"Added document {documents.add(db, path).name}")
        else:
            for ds in datasets.ingest_upload(db, path, path.name):
                print(f"Loaded {ds.file_name}: {ds.rows:,} rows, {ds.columns} columns")
    choices = [o["id"] for o in llm_chat.options()] + [autopilot.BUILTIN]
    model = args.model or choices[0]
    if model not in choices:
        sys.exit(f"Model '{model}' is not available. Available: {', '.join(choices)}")
    row = AgentSession(title="Terminal chat", events=[])
    db.add(row)
    db.commit()

    def show(events) -> dict | None:
        waiting = None
        for e in events:
            if e["type"] == "tool_call":
                print(f"  > {e['name']} {json.dumps(e['args'], ensure_ascii=False)[:160]}")
            elif e["type"] == "tool_result" and not e["ok"]:
                print(f"    problem: {str(e['result'].get('error'))[:200]}")
            elif e["type"] == "approval":
                waiting = e
            elif e["type"] == "message":
                print(f"\n{e['text']}")
                if e.get("unsupported"):
                    print(f"[Not found in any result: {', '.join(f'{n:g}' for n in e['unsupported'])}]")
            elif e["type"] == "error":
                print(f"\nError: {e['text']}")
        return waiting

    def turn(text: str) -> None:
        waiting = show(autopilot.send(db, row, text, model))
        while waiting:
            print(f"\nThe agent wants to use {waiting['name']}:\n")
            print(waiting["args"].get("code") or json.dumps(waiting["args"], indent=2))
            try:
                yes = input("\nAllow this? [y/N] ").strip().lower() in {"y", "yes"}
            except EOFError:
                yes = False
            waiting = show(autopilot.decide(db, row, waiting["id"], yes))

    if args.ask:
        turn(args.ask)
        return
    print(f"QueryMind · {model} · type your question, or 'exit'")
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text.lower() in {"exit", "quit", "/exit", "/quit", "bye"}:
            return
        if text:
            turn(text)


def report(args) -> None:
    os.environ.setdefault("EMBEDDING_BACKEND", "hashing")  # no search is needed here
    _local(args)
    import webbrowser

    from app.database import SessionLocal, init_db
    from app.services import datasets, html_report
    path = args.file.expanduser()
    if not path.is_file():
        sys.exit(f"File not found: {path}")
    out = (args.output or path.with_name(f"{path.stem}_report.html")).expanduser()
    if out.exists() and not args.overwrite:
        sys.exit(f"{out} already exists. Use --overwrite, or another name with --output.")
    init_db()
    db = SessionLocal()
    ds = None
    try:
        ds = datasets.ingest_file(db, path, path.name, index=False)
        out.write_text(html_report.build(db, str(ds.id), args.focus)[1], encoding="utf-8")
    except ValueError as exc:
        sys.exit(str(exc))
    finally:
        if ds is not None:  # the report is the result; do not leave a copy of the data behind
            datasets.delete_dataset(db, ds, indexed=False)
        db.close()
    print(f"Report: {out.resolve()}")
    if not args.no_browser:
        webbrowser.open(out.resolve().as_uri())


def user(args) -> None:
    """For the person who runs a hosted QueryMind. Run it where the server's settings are."""
    import getpass

    from sqlalchemy import select

    from app.database import SessionLocal, init_db
    from app.database.models import User
    from app.services import accounts
    init_db()
    with SessionLocal() as db:
        try:
            if args.action == "list":
                for u in db.scalars(select(User).order_by(User.id)):
                    print(f"{u.id:>5}  {u.plan:<8} {u.created_at:%Y-%m-%d}  {u.email}")
            elif not args.email:
                sys.exit("Give the account's email address.")
            elif args.action == "plan":
                accounts.set_plan(db, args.email, args.value or "")
                print(f"{args.email} is now on the {args.value} plan.")
            else:
                row = db.scalar(select(User).where(User.email == args.email.strip().lower()))
                if row is None:
                    sys.exit(f"No account with {args.email}.")
                accounts.set_password(db, row, getpass.getpass("New password: "))
                print("Password changed. The person is signed out everywhere.")
        except accounts.AuthError as exc:
            sys.exit(str(exc))


def doctor(args) -> None:
    _local(args)
    import importlib.util

    from app.config import settings
    from app.llm import chat as llm_chat
    from app.main import STATIC_DIR
    ok = lambda good, text, hint="": print(f"[{'ok' if good else '--'}] {text}" + (f"\n     {hint}" if hint and not good else ""))  # noqa: E731
    ok(True, f"Python {sys.version.split()[0]}, data in {settings.storage_dir}")
    ok((STATIC_DIR / "index.html").is_file(), "Web pages", "Run `npm ci && npm run build` in frontend/")
    models = llm_chat.options()
    ok(bool(models), "AI model: " + (", ".join(m["id"] for m in models) or "none (built-in rules still work)"),
       "Free and private: install Ollama from https://ollama.com, then run `ollama pull qwen3.5:4b`")
    for module, what in (("xgboost", "XGBoost models"), ("sentence_transformers", "Semantic search (otherwise keyword-style vectors)"),
                         ("anthropic", "Claude support")):
        ok(importlib.util.find_spec(module) is not None, what, f"Optional: pip install {module.replace('_', '-')}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="querymind", description="Local-first AI data scientist")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help, folder=True):
        s = sub.add_parser(name, help=help)
        s.set_defaults(fn=fn)
        if folder:
            s.add_argument("--folder", action="append", metavar="PATH", help="let the agent read files here (repeatable)")
        return s

    s = add("serve", serve, "start the web app")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--no-browser", action="store_true")
    s = add("mcp", mcp, "run the MCP server over stdio")
    s.add_argument("--allow-execute", action="store_true",
                   help="also offer run_python and delete_dataset; your AI app must ask you before each use")
    s = add("connect", connect, "connect an AI app to QueryMind")
    s.add_argument("client", choices=["claude-desktop", "claude-code", "cursor", "vscode", "other"])
    s.add_argument("--config", type=Path, help="settings file to change (claude-desktop only)")
    s = add("report", report, "write a complete analysis of one file", folder=False)
    s.add_argument("file", type=Path)
    s.add_argument("--focus", help="metric the report is about, for example revenue or churn_rate")
    s.add_argument("--output", type=Path, help="default: FILE_report.html next to the file")
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--no-browser", action="store_true")
    s = add("chat", chat, "talk to the agent in the terminal")
    s.add_argument("files", nargs="*", help="data or document files to load first")
    s.add_argument("--ask", help="ask one question and exit")
    s.add_argument("--model", help="for example ollama:qwen3.5:4b, or builtin")
    s = add("user", user, "manage accounts of a hosted installation", folder=False)
    s.add_argument("action", choices=["list", "plan", "password"])
    s.add_argument("email", nargs="?")
    s.add_argument("value", nargs="?", help="plan name, for `plan`")
    add("doctor", doctor, "check the installation", folder=False)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
