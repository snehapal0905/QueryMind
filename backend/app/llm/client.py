"""Minimal LLM client (Groq or Gemini over plain HTTPS, no vendor SDK).

`complete_json` asks for a JSON object and parses it. Every caller has a deterministic
fallback, so `LLMUnavailable` is a normal, handled outcome — QueryMind still works with
no API key, just with rule-based planning/SQL instead of LLM reasoning.
"""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from contextvars import ContextVar

import httpx

from app.config import settings


class LLMUnavailable(RuntimeError):
    pass


_rules_only: ContextVar[bool] = ContextVar("rules_only", default=False)


@contextmanager
def rules_only():
    """Run a block of the classic pipeline without any LLM, whatever is configured."""
    token = _rules_only.set(True)
    try:
        yield
    finally:
        _rules_only.reset(token)


def provider() -> str | None:
    if _rules_only.get():
        return None
    p = settings.llm_provider
    if p in {"ollama", "anthropic", "openai"}:  # served through the tool-calling client
        return p if _chat_option(p) else None
    if p == "groq" and settings.groq_api_key:
        return "groq"
    if p == "gemini" and settings.gemini_api_key:
        return "gemini"
    if p != "none":  # configured provider has no key: use whichever key exists
        if settings.groq_api_key:
            return "groq"
        if settings.gemini_api_key:
            return "gemini"
    return None


def _chat_option(kind: str) -> str | None:
    from app.llm import chat
    return next((o["id"] for o in chat.options() if o["id"].startswith(f"{kind}:")), None)


def _via_chat(kind: str, system: str, user: str) -> str:
    from app.llm import chat
    session = chat.open_chat(_chat_option(kind) or "", system, [])
    session.add_user(user)
    return "".join(session.stream())


def is_available() -> bool:
    return provider() is not None


def model_name() -> str:
    p = provider()
    if p in {"ollama", "anthropic", "openai"}:
        return (_chat_option(p) or "rule-based").split(":", 1)[-1]
    return {"groq": settings.groq_model, "gemini": settings.gemini_model}.get(p or "", "rule-based")


def _groq(system: str, user: str, json_mode: bool) -> str:
    body = {"model": settings.groq_model, "temperature": 0.1,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    r = httpx.post("https://api.groq.com/openai/v1/chat/completions", json=body, timeout=60,
                   headers={"Authorization": f"Bearer {settings.groq_api_key}"})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def _gemini(system: str, user: str, json_mode: bool) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent"
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0.1}}
    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"
    r = httpx.post(url, json=body, timeout=60, headers={"x-goog-api-key": settings.gemini_api_key})
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def complete(system: str, user: str, json_mode: bool = False) -> str:
    p = provider()
    if p is None:
        raise LLMUnavailable("No LLM API key configured")
    if p in {"ollama", "anthropic", "openai"}:
        return _via_chat(p, system, user)
    try:
        return (_groq if p == "groq" else _gemini)(system, user, json_mode)
    except (httpx.HTTPError, KeyError, IndexError) as exc:
        raise LLMUnavailable(f"{p} request failed: {exc}") from exc


def complete_json(system: str, user: str) -> dict:
    text = complete(system, user, json_mode=True)
    match = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(match.group(0) if match else text)
    except json.JSONDecodeError as exc:
        raise LLMUnavailable(f"LLM returned invalid JSON: {exc}") from exc
