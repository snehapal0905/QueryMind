"""Tool-calling chat over five kinds of provider, behind one small interface.

    chat = open_chat("ollama:qwen3.5:4b", system, tools)
    chat.add_user("Which region sells most?")
    for text in chat.stream(): ...          # visible text as it is written
    chat.turn.calls                         # tool calls to run, then chat.add_results(...)

Each class keeps the conversation in its provider's own format and only ever appends to it
(Ollama's may shorten old tool output, because a small context window silently drops text).
"""
from __future__ import annotations

import importlib.util
import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import httpx

from app.config import settings
from app.llm.client import LLMUnavailable


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict
    error: str | None = None  # arguments that were not valid JSON


@dataclass
class Turn:
    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)


def _parse_args(raw) -> tuple[dict, str | None]:
    if isinstance(raw, dict):
        return raw, None
    try:
        value = json.loads(raw or "{}")
        return (value, None) if isinstance(value, dict) else ({}, "Tool arguments must be a JSON object.")
    except json.JSONDecodeError as exc:
        return {}, f"Tool arguments were not valid JSON: {exc}"


class Chat:
    result_limit = 20_000  # characters of one tool result shown to the model
    compact = False        # use the short tool list and prompt

    def __init__(self, model: str, system: str, tools: list):
        self.model, self.system, self.tools = model, system, tools
        self.turn = Turn()

    def add_user(self, text: str) -> None: raise NotImplementedError
    def add_assistant(self, text: str) -> None: raise NotImplementedError
    def add_results(self, results: list[tuple[ToolCall, str, bool]]) -> None: raise NotImplementedError
    def stream(self) -> Iterator[str]: raise NotImplementedError


class OpenAIChat(Chat):
    """OpenAI, Groq, Gemini (its OpenAI-compatible endpoint), OpenRouter, LM Studio, vLLM ..."""

    def __init__(self, model, system, tools, base_url: str, api_key: str):
        super().__init__(model, system, tools)
        self.url, self.key = base_url.rstrip("/") + "/chat/completions", api_key
        self.messages: list[dict] = [{"role": "system", "content": system}]

    def add_user(self, text):
        self.messages.append({"role": "user", "content": text})

    def add_assistant(self, text):
        self.messages.append({"role": "assistant", "content": text})

    def add_results(self, results):
        self.messages += [{"role": "tool", "tool_call_id": c.id, "content": text} for c, text, _ in results]

    def stream(self):
        body = {"model": self.model, "messages": self.messages, "stream": True}
        if self.tools:
            body["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                               "parameters": t.schema}} for t in self.tools]
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        for attempt in range(3):
            text, parts = "", {}
            try:
                with httpx.stream("POST", self.url, json=body, headers=headers, timeout=httpx.Timeout(180, connect=10)) as r:
                    if r.status_code in {429, 500, 502, 503} and attempt < 2:
                        try:
                            wait = float(r.headers.get("retry-after", ""))
                        except ValueError:
                            wait = 2.0 * (attempt + 1)
                        if wait <= 30:
                            time.sleep(wait)
                            continue
                    if r.status_code >= 400:
                        raise LLMUnavailable(f"{self.model}: HTTP {r.status_code} {r.read().decode('utf-8', 'replace')[:300]}")
                    for line in r.iter_lines():
                        if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                            continue
                        choices = json.loads(line[5:]).get("choices") or []
                        delta = (choices[0].get("delta") or {}) if choices else {}
                        if delta.get("content"):
                            text += delta["content"]
                            yield delta["content"]
                        for i, tc in enumerate(delta.get("tool_calls") or []):
                            slot = parts.setdefault(tc.get("index", i), {"id": "", "name": "", "args": "", "raw": {}})
                            slot["id"] = tc.get("id") or slot["id"]
                            slot["raw"] |= {k: v for k, v in tc.items() if k not in {"index", "id", "type", "function"}}
                            fn = tc.get("function") or {}
                            slot["name"] += fn.get("name") or ""
                            slot["args"] += fn.get("arguments") or ""
            except (httpx.HTTPError, json.JSONDecodeError) as exc:
                raise LLMUnavailable(f"{self.model}: {type(exc).__name__}: {exc}") from exc
            break
        calls = []
        for i, slot in sorted(parts.items()):
            args, err = _parse_args(slot["args"])
            calls.append(ToolCall(slot["id"] or f"call_{len(self.messages)}_{i}", slot["name"], args, err))
        msg: dict = {"role": "assistant", "content": text or None}
        if calls:
            # Extra fields (Gemini's thought signatures) must be sent back unchanged.
            msg["tool_calls"] = [{"id": c.id, "type": "function", **slot["raw"],
                                  "function": {"name": c.name, "arguments": json.dumps(c.args)}}
                                 for c, (_, slot) in zip(calls, sorted(parts.items()))]
        elif not text:
            msg["content"] = ""
        self.messages.append(msg)
        self.turn = Turn(text, calls)


class OllamaChat(Chat):
    """A model on this computer. Nothing leaves the machine."""
    result_limit = 5_000
    compact = True
    context = 12_288

    def __init__(self, model, system, tools):
        super().__init__(model, system, tools)
        self.messages: list[dict] = [{"role": "system", "content": system}]
        info = next((m for m in ollama_models() if m["name"] == model), {})
        self.thinking = "thinking" in info.get("capabilities", [])

    def add_user(self, text):
        self.messages.append({"role": "user", "content": text})

    def add_assistant(self, text):
        self.messages.append({"role": "assistant", "content": text})

    def add_results(self, results):
        self.messages += [{"role": "tool", "tool_name": c.name, "content": text} for c, text, _ in results]

    def _fit(self) -> None:
        """Shorten the oldest tool results until the conversation fits the context window."""
        size = lambda: sum(len(m["content"]) for m in self.messages) / 3.2  # noqa: E731  characters per token
        for m in self.messages[:-2]:
            if size() < self.context * 0.6:
                return
            if m["role"] == "tool" and len(m["content"]) > 300:
                m["content"] = m["content"][:250] + " … (shortened; run the tool again if you need the rest)"

    def stream(self):
        self._fit()
        body = {"model": self.model, "messages": self.messages, "stream": True, "keep_alive": "10m",
                "options": {"temperature": 0, "num_ctx": self.context}}
        if self.tools:
            body["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                               "parameters": t.schema}} for t in self.tools]
        if self.thinking:
            body["think"] = False  # thinking is too slow on a CPU to be useful here
        text, raw = "", []
        try:
            with httpx.stream("POST", f"{settings.ollama_url}/api/chat", json=body,
                              timeout=httpx.Timeout(600, connect=5)) as r:
                if r.status_code >= 400:
                    raise LLMUnavailable(f"Ollama: {r.read().decode('utf-8', 'replace')[:300]}")
                for line in r.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise LLMUnavailable(f"Ollama: {data['error']}")
                    msg = data.get("message") or {}
                    if msg.get("content"):
                        text += msg["content"]
                        yield msg["content"]
                    raw += msg.get("tool_calls") or []
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise LLMUnavailable(f"Ollama: {type(exc).__name__}: {exc}") from exc
        self.messages.append({"role": "assistant", "content": text, **({"tool_calls": raw} if raw else {})})
        calls = []
        for i, tc in enumerate(raw):
            args, err = _parse_args((tc.get("function") or {}).get("arguments"))
            calls.append(ToolCall(tc.get("id") or f"call_{len(self.messages)}_{i}", tc["function"]["name"], args, err))
        self.turn = Turn(text, calls)


class ClaudeChat(Chat):
    """Claude through the official SDK. Uses a server-side fallback model if a request is declined."""
    result_limit = 40_000

    def __init__(self, model, system, tools):
        super().__init__(model, system, tools)
        import anthropic
        self.sdk = anthropic
        self.client = anthropic.Anthropic()
        self.messages: list = []

    def add_user(self, text):
        self.messages.append({"role": "user", "content": text})

    def add_assistant(self, text):
        self.messages.append({"role": "assistant", "content": text})

    def add_results(self, results):
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": c.id, "content": text, "is_error": bad} for c, text, bad in results]})

    def stream(self):
        kwargs = {"model": self.model, "max_tokens": 32_000, "system": self.system, "messages": self.messages,
                  "cache_control": {"type": "ephemeral"}, "output_config": {"effort": "medium"},
                  "betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        if self.tools:
            kwargs["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.schema} for t in self.tools]
        try:
            with self.client.beta.messages.stream(**kwargs) as s:
                yield from s.text_stream
                msg = s.get_final_message()
        except self.sdk.AuthenticationError as exc:
            raise LLMUnavailable("Claude: sign-in failed. Check ANTHROPIC_API_KEY.") from exc
        except self.sdk.RateLimitError as exc:
            raise LLMUnavailable("Claude: rate limit reached. Try again shortly.") from exc
        except self.sdk.APIStatusError as exc:
            raise LLMUnavailable(f"Claude: HTTP {exc.status_code} {exc.message}") from exc
        except self.sdk.APIConnectionError as exc:
            raise LLMUnavailable("Claude: could not connect.") from exc
        if msg.stop_reason == "refusal":
            raise LLMUnavailable("Claude declined this request.")
        if msg.stop_reason == "max_tokens":
            raise LLMUnavailable("Claude's reply was cut off at the length limit. Ask for something smaller.")
        self.messages.append({"role": "assistant", "content": msg.content})  # unchanged, thinking blocks included
        self.turn = Turn("".join(b.text for b in msg.content if b.type == "text"),
                         [ToolCall(b.id, b.name, dict(b.input)) for b in msg.content if b.type == "tool_use"]
                         if msg.stop_reason == "tool_use" else [])


# ------------------------------------------------------------------ which models can be used

_ollama_cache: tuple[float, list[dict]] = (0.0, [])


def ollama_models() -> list[dict]:
    """Installed Ollama models that can call tools; empty when Ollama is not running."""
    global _ollama_cache
    if time.monotonic() - _ollama_cache[0] < 15 and _ollama_cache[0]:
        return _ollama_cache[1]
    try:
        data = httpx.get(f"{settings.ollama_url}/api/tags", timeout=1.5).json().get("models", [])
    except (httpx.HTTPError, ValueError):
        data = []
    found = [m for m in data if "tools" in m.get("capabilities", ["tools"])]
    _ollama_cache = (time.monotonic(), found)
    return found


def _claude_ready() -> bool:
    return bool(importlib.util.find_spec("anthropic")) and any(
        os.getenv(k) for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"))


def _size(m: dict) -> float:
    try:
        return float(str(m.get("details", {}).get("parameter_size", "0")).rstrip("BM")) \
            / (1000 if str(m["details"]["parameter_size"]).endswith("M") else 1)
    except (ValueError, KeyError):
        return 0.0


def options() -> list[dict]:
    """Every model that would work right now, best default first."""
    out = []
    if _claude_ready():
        out.append({"id": f"anthropic:{settings.anthropic_model}", "label": f"Claude · {settings.anthropic_model}", "local": False})
    if settings.openai_model and (settings.openai_api_key or settings.openai_base_url):
        host = httpx.URL(settings.openai_base_url or "https://api.openai.com").host
        out.append({"id": f"openai:{settings.openai_model}", "label": f"{settings.openai_model} · {host}",
                    "local": host in {"localhost", "127.0.0.1"}})
    if settings.groq_api_key:
        out.append({"id": f"groq:{settings.groq_model}", "label": f"Groq · {settings.groq_model}", "local": False})
    if settings.gemini_api_key:
        out.append({"id": f"gemini:{settings.gemini_model}", "label": f"Gemini · {settings.gemini_model}", "local": False})
    # Local models: the configured one, then the largest that a laptop CPU runs at a usable speed.
    usable = sorted(ollama_models(), key=lambda m: (m["name"] != settings.ollama_model, _size(m) > 9, -_size(m)))
    out += [{"id": f"ollama:{m['name']}", "label": f"{m['name']} · on this computer", "local": True} for m in usable]
    out.sort(key=lambda o: o["id"].split(":")[0] != settings.llm_provider)  # stable: configured provider first
    return [] if settings.llm_provider == "none" else out


def open_chat(model_id: str, system: str, tools: list) -> Chat:
    if model_id not in {o["id"] for o in options()}:
        raise LLMUnavailable(f"The model '{model_id}' is not available.")
    kind, model = model_id.split(":", 1)
    if kind == "anthropic":
        return ClaudeChat(model, system, tools)
    if kind == "ollama":
        return OllamaChat(model, system, tools)
    base, key = {
        "openai": (settings.openai_base_url or "https://api.openai.com/v1", settings.openai_api_key),
        "groq": ("https://api.groq.com/openai/v1", settings.groq_api_key),
        "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", settings.gemini_api_key),
    }[kind]
    return OpenAIChat(model, system, tools, base, key)
