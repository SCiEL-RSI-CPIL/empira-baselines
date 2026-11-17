"""Dependency-free chat client for the metered gateway (OpenAI-compatible).

Configuration comes from the environment set by the runner:
``OPENAI_BASE_URL`` (``http://127.0.0.1:<port>/run/<run_id>/v1``),
``OPENAI_API_KEY`` (the gateway's local key) and ``AR_MODEL``.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request


class BudgetExhausted(RuntimeError):
    """The gateway refused a request because the run or campaign cap is reached."""


class LLM:
    def __init__(self, base_url=None, api_key=None, model=None, temperature=0.8, max_tokens=4096):
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8790/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "sk-local-autoresearch")
        self.model = model or os.environ.get("AR_MODEL", "anthropic/claude-haiku-5.5")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._lock = threading.Lock()

    def chat(self, messages, temperature=None, max_tokens=None, system=None) -> str:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        if system:
            messages = [{"role": "system", "content": system}] + list(messages)
        body = json.dumps({"model": self.model, "messages": messages,
                           "temperature": self.temperature if temperature is None else temperature,
                           "max_tokens": max_tokens or self.max_tokens}).encode()
        delay = 2.0
        for attempt in range(5):
            req = urllib.request.Request(self.base_url + "/chat/completions", data=body, method="POST",
                                         headers={"Authorization": "Bearer " + self.api_key,
                                                  "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    data = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                if e.code == 402:
                    raise BudgetExhausted(e.read().decode(errors="replace")[:300]) from None
                if attempt == 4 or e.code in (400, 401, 404):
                    raise RuntimeError(f"LLM HTTP {e.code}: {e.read()[:300]!r}") from None
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                if attempt == 4:
                    raise RuntimeError(f"LLM transport error: {e}") from None
            time.sleep(delay)
            delay *= 2
        usage = data.get("usage") or {}
        with self._lock:
            self.calls += 1
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)
        return data["choices"][0]["message"].get("content") or ""

    def __call__(self, prompt, **kw):
        return self.chat(prompt, **kw)
