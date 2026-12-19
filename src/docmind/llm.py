"""Minimal Anthropic Messages client. Returns None when no key is set or the call fails,
so every feature has an honest non-LLM fallback."""
import os

import httpx

URL = "https://api.anthropic.com/v1/messages"
_transport: httpx.BaseTransport | None = None  # tests inject a MockTransport


def available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def complete(system: str, user: str, max_tokens: int = 700, temperature: float = 0.2) -> str | None:
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        with httpx.Client(transport=_transport, timeout=45) as c:
            r = c.post(URL, headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                       json={"model": os.getenv("DOCMIND_LLM_MODEL", "claude-sonnet-5-5"),
                             "max_tokens": max_tokens, "temperature": temperature, "system": system,
                             "messages": [{"role": "user", "content": user}]})
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json()["content"]).strip() or None
    except Exception:
        return None
