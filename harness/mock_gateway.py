"""Offline stand-in for harness.gateway: answers every chat request with the task's seed block (in a python
fence, plus a numbered comment so candidates differ). No network, no money. For testing the agents
end to end (startup, evaluation plumbing, budget stop) before spending on real runs.

    ./bench run smoke --mock              (starts this server, runs the experiment against it, stops it)

Frameworks that need a specific reply format (diffs, JSON, tags) get unusable candidates, so this checks
plumbing, not search quality. Serves OpenAI chat completions (incl. stream), Anthropic /messages and
/v1/usage (which harness.runner reads at start).
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.task import Task  # noqa: E402

COUNT = itertools.count(1)
SEEDS = {}


def seed_for(path):
    # /run/<campaign>.<agent>.<task>.s<seed>/v1/...
    try:
        run = path.split("/run/", 1)[1].split("/", 1)[0]
        task = run.split(".")[2].removesuffix("__task")
    except IndexError:
        return "def f():\n    return 0\n"
    if task not in SEEDS:
        SEEDS[task] = Task(task).block
    return SEEDS[task]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.endswith("/v1/usage"):
            return self._json({"model": "mock", "total_charged_usd": "0", "campaign_cap_usd": "225", "runs": {}})
        if self.path.endswith("/models"):
            return self._json({"data": [{"id": "anthropic/claude-haiku-5.5", "object": "model"}]})
        self._json({"ok": True})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        k = next(COUNT)
        text = f"Here is an improved version.\n```python\n{seed_for(self.path).rstrip()}\n# mock variant {k}\n```\n"
        usage = {"prompt_tokens": 100, "completion_tokens": 100, "total_tokens": 200, "cost": 0.0}
        if self.path.endswith("/messages"):  # Anthropic API
            return self._json({"id": f"msg_{k}", "type": "message", "role": "assistant", "model": body.get("model"),
                               "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                               "usage": {"input_tokens": 100, "output_tokens": 100}})
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in ({"role": "assistant", "content": text}, {}):
                d = {"id": f"c{k}", "object": "chat.completion.chunk", "created": int(time.time()), "model": "mock",
                     "choices": [{"index": 0, "delta": chunk, "finish_reason": None if chunk else "stop"}]}
                self.wfile.write(f"data: {json.dumps(d)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        self._json({"id": f"c{k}", "object": "chat.completion", "created": int(time.time()), "model": "mock",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": usage})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8799)
    a = ap.parse_args()
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
