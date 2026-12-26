"""Each model provider's wire format, against a local fake server. No key and no network are used."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from app.config import settings
from app.llm import chat

TOOL = SimpleNamespace(name="run_sql", description="Run SQL", schema={"type": "object", "properties": {"sql": {"type": "string"}}})


def sse(*events, named=False):
    return "".join((f"event: {e['type']}\n" if named else "") + f"data: {json.dumps(e)}\n\n" for e in events)


def claude(*blocks, stop):
    out = [{"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "x", "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}}]
    for i, (start, *deltas) in enumerate(blocks):
        out += [{"type": "content_block_start", "index": i, "content_block": start},
                *({"type": "content_block_delta", "index": i, "delta": d} for d in deltas),
                {"type": "content_block_stop", "index": i}]
    out += [{"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 5}},
            {"type": "message_stop"}]
    return sse(*out, named=True)


@pytest.fixture
def server():
    state = SimpleNamespace(replies=[], seen=[], status=[])

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            state.seen.append((dict(self.headers), json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            status = state.status.pop(0) if state.status else 200
            body = (state.replies.pop(0) if status == 200 else '{"error": {"message": "busy"}}').encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream" if status == 200 else "application/json")
            self.send_header("Retry-After", "0")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a): pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{http.server_port}"
    yield state
    http.shutdown()
    http.server_close()


def two_turns(c):
    """One tool call, then an answer. Returns the text streamed in each turn."""
    c.add_user("How many rows?")
    first = "".join(c.stream())
    call, = c.turn.calls
    assert (call.name, call.args, call.error) == ("run_sql", {"sql": "SELECT 1"}, None)
    c.add_results([(call, '{"rows": [[1]]}', False)])
    second = "".join(c.stream())
    assert c.turn.calls == []
    return first, second


def test_openai_format_joins_split_arguments_and_retries(server):
    piece = lambda d: {"choices": [{"delta": d}]}  # noqa: E731
    server.status = [429]
    server.replies = [
        sse(piece({"content": "Looking. "}),
            piece({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "run_sql", "arguments": '{"sql": "SEL'},
                                   "extra_content": {"google": {"thought_signature": "s"}}}]}),
            piece({"tool_calls": [{"index": 0, "function": {"arguments": 'ECT 1"}'}}]})) + "data: [DONE]\n\n",
        sse(piece({"content": "One "}), piece({"content": "row."}))]
    assert two_turns(chat.OpenAIChat("m", "sys", [TOOL], server.url, "key")) == ("Looking. ", "One row.")
    sent = server.seen[-1][1]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool"]
    assert sent[2]["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "s"}}
    assert sent[3]["tool_call_id"] == "c1"


def test_ollama_format(server, monkeypatch):
    old = settings.ollama_url
    object.__setattr__(settings, "ollama_url", server.url)
    monkeypatch.setattr(chat, "ollama_models", lambda: [{"name": "m", "capabilities": ["tools", "thinking"]}])
    server.replies = [json.dumps({"message": {"content": "", "tool_calls": [{"function": {"name": "run_sql", "arguments": {"sql": "SELECT 1"}}}]}}) + "\n",
                      json.dumps({"message": {"content": "One row."}, "done": True}) + "\n"]
    try:
        assert two_turns(chat.OllamaChat("m", "sys", [TOOL])) == ("", "One row.")
    finally:
        object.__setattr__(settings, "ollama_url", old)
    assert server.seen[0][1]["think"] is False


@pytest.fixture
def claude_env(server, monkeypatch):
    pytest.importorskip("anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)


def test_claude_format_returns_thinking_blocks_unchanged(server, claude_env):
    server.replies = [
        claude(({"type": "thinking", "thinking": "", "signature": ""}, {"type": "signature_delta", "signature": "sig"}),
               ({"type": "tool_use", "id": "t1", "name": "run_sql", "input": {}},
                {"type": "input_json_delta", "partial_json": '{"sql": "SELECT 1"}'}), stop="tool_use"),
        claude(({"type": "text", "text": ""}, {"type": "text_delta", "text": "One row."}), stop="end_turn")]
    assert two_turns(chat.ClaudeChat("claude-opus-5-6", "sys", [TOOL])) == ("", "One row.")
    headers, body = server.seen[-1]
    assert body["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in str(headers)
    assert not {"temperature", "tool_choice"} & set(body)
    thinking, use = body["messages"][1]["content"]
    assert (thinking["type"], thinking["signature"], use["id"]) == ("thinking", "sig", "t1")
    assert body["messages"][2]["content"][0]["tool_use_id"] == "t1"


def test_claude_cut_off_reply_runs_no_tools(server, claude_env):
    server.replies = [claude(({"type": "tool_use", "id": "t1", "name": "run_sql", "input": {}},
                              {"type": "input_json_delta", "partial_json": '{"sql": "SEL'}), stop="max_tokens")]
    c = chat.ClaudeChat("claude-opus-5-6", "sys", [TOOL])
    c.add_user("x")
    with pytest.raises(chat.LLMUnavailable):
        list(c.stream())
    assert c.turn.calls == []
