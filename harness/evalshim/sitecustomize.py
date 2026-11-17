"""Route autoresearch-tasks' in-evaluator OpenRouter calls through the metered gateway.

Loaded automatically (via PYTHONPATH) in evaluator subprocesses when
ARTASK_GATEWAY_URL is set; the task library itself is not modified.
"""
import os
import urllib.request

_URL = os.environ.get("ARTASK_GATEWAY_URL")
_KEY = os.environ.get("ARTASK_GATEWAY_KEY", "sk-local-autoresearch")
if _URL:
    _orig_init = urllib.request.Request.__init__

    def _init(self, url, *args, **kwargs):
        if isinstance(url, str) and url.startswith("https://openrouter.ai/api/v1/chat/completions"):
            url = _URL
            headers = dict(kwargs.get("headers") or {})
            headers["Authorization"] = "Bearer " + _KEY
            kwargs["headers"] = headers
        _orig_init(self, url, *args, **kwargs)

    urllib.request.Request.__init__ = _init


# The suite's reservation check prices models it does not list at $10/$40 per M tokens,
# ~100x the real price of the campaign's task model (google/gemini-2.5-flash-lite), so
# candidates asking for >~1250 output tokens or making several calls per item were refused
# mid-evaluation. Give it the gateway's own (conservative) price when its llm module loads.
import importlib.abc
import importlib.machinery
import sys

_TASK_PRICES = {"google/gemini-2.5-flash-lite": (0.12, 0.50)}


class _PricePatch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name != "autoresearch_suite.llm":
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def _exec(module):
            exec_module(module)
            for model, price in _TASK_PRICES.items():
                module.PRICES.setdefault(model, price)

        spec.loader.exec_module = _exec
        return spec


sys.meta_path.insert(0, _PricePatch())
