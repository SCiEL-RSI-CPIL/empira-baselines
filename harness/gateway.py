"""Metered OpenAI-compatible gateway in front of OpenRouter.

Every agent framework talks to this local server instead of a provider. It

* forces one evaluation model (whatever model name the framework asks for),
* attributes each request to a run through the URL path
  ``http://127.0.0.1:<port>/run/<run_id>/v1/chat/completions``,
* reserves a conservative charge before sending, settles with OpenRouter's
  reported ``usage.cost`` and refuses requests (HTTP 402) that would exceed
  the run's cap or the campaign cap,
* retries transient provider failures (429/5xx/timeouts) transparently,
* converts ``stream: true`` requests into a synthesized SSE stream, and
* logs every request/response pair per run for later analysis.

Run caps are read from ``<state_dir>/runs/<run_id>.json`` (``{"cap_usd": 0.5}``);
the campaign ledger lives in ``<state_dir>/ledger.jsonl``.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UPSTREAM = "https://openrouter.ai/api/v1/chat/completions"
ANTHROPIC_UPSTREAM = "https://openrouter.ai/api/v1/messages"
# Model names CLI agents may insist on; all are served by the campaign model.
ALIASES = ["claude-haiku-4-5", "claude-haiku-4-5-20251001", "claude-sonnet-4-5", "claude-sonnet-4-5-20250929",
           "claude-opus-4-1", "claude-3-5-haiku-latest", "claude-haiku-5-5", "claude-sonnet-5-5", "gpt-4o", "gpt-4o-mini"]
MILLION = Decimal(1_000_000)
RUN_RE = re.compile(r"^/run/([A-Za-z0-9_.+-]{1,200})(/v1)?(/.*)$")


class Gateway:
    def __init__(self, api_key, model, state_dir, campaign_cap_usd, prompt_price, completion_price,
                 default_max_tokens=8192, max_tokens_cap=16384, reasoning=None, local_key="local",
                 request_timeout=300, provider=None, task_models=None):
        self.api_key = api_key
        self.model = model
        self.state = Path(state_dir)
        (self.state / "runs").mkdir(parents=True, exist_ok=True)
        (self.state / "logs").mkdir(parents=True, exist_ok=True)
        self.campaign_cap = Decimal(str(campaign_cap_usd))
        self.prompt_price = Decimal(str(prompt_price))
        self.completion_price = Decimal(str(completion_price))
        self.default_max_tokens = default_max_tokens
        self.max_tokens_cap = max_tokens_cap
        self.reasoning = reasoning
        self.local_key = local_key
        self.request_timeout = request_timeout
        self.provider = provider
        # model -> (prompt_price, completion_price): models evaluators may request by name
        self.task_models = {k: (Decimal(str(v[0])), Decimal(str(v[1]))) for k, v in (task_models or {}).items()}
        self.lock = threading.Lock()
        self.ledger_path = self.state / "ledger.jsonl"
        self.spent = {}          # run_id -> Decimal charged (settled + outstanding reservations)
        self.total = Decimal(0)
        self.outstanding = {}    # request id -> (run_id, reservation)
        self._load()
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    # ---------------------------------------------------------------- ledger
    def _load(self):
        if not self.ledger_path.exists():
            return
        for line in self.ledger_path.read_text().splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            cost = Decimal(str(e.get("charged_usd", "0")))
            self.spent[e["run"]] = self.spent.get(e["run"], Decimal(0)) + cost
            self.total += cost

    def _append_ledger(self, entry):
        with open(self.ledger_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def run_cap(self, run_id):
        p = self.state / "runs" / f"{run_id}.json"
        if p.exists():
            try:
                return Decimal(str(json.loads(p.read_text()).get("cap_usd", "0.5")))
            except (json.JSONDecodeError, OSError):
                pass
        return Decimal("0.25")  # unregistered runs get a small default cap

    def reserve(self, run_id, payload):
        prompt_bytes = len(json.dumps(payload.get("messages", []), ensure_ascii=False).encode()) + \
            len(json.dumps(payload.get("tools", []), ensure_ascii=False).encode())
        # bytes >= tokens for every tokenizer we use; completion bounded by max_tokens
        pp, cp = self.task_models.get(payload["model"], (self.prompt_price, self.completion_price))
        reservation = (Decimal(prompt_bytes + 1024) * pp + Decimal(payload["max_tokens"]) * cp) / MILLION
        with self.lock:
            run_spent = self.spent.get(run_id, Decimal(0))
            if self.total + reservation > self.campaign_cap:
                return None, "campaign budget exhausted"
            if run_spent + reservation > self.run_cap(run_id):
                return None, "run budget exhausted"
            rid = f"{time.time_ns()}-{random.randrange(1 << 30)}"
            self.outstanding[rid] = (run_id, reservation)
            self.spent[run_id] = run_spent + reservation
            self.total += reservation
            return rid, None

    def settle(self, rid, cost, meta):
        with self.lock:
            run_id, reservation = self.outstanding.pop(rid)
            charged = reservation if cost is None else Decimal(str(cost))
            self.spent[run_id] += charged - reservation
            self.total += charged - reservation
            entry = {"t": time.time(), "run": run_id, "charged_usd": str(charged),
                     "verified": cost is not None, **meta}
            self._append_ledger(entry)

    def usage(self):
        with self.lock:
            return {"model": self.model, "campaign_cap_usd": str(self.campaign_cap),
                    "total_charged_usd": str(self.total),
                    "runs": {k: str(v) for k, v in sorted(self.spent.items())}}

    # --------------------------------------------------------------- request
    def build_payload(self, req):
        payload = {k: v for k, v in req.items() if k in {
            "messages", "temperature", "top_p", "stop", "tools", "tool_choice", "response_format",
            "seed", "presence_penalty", "frequency_penalty", "parallel_tool_calls"}}
        if not isinstance(payload.get("messages"), list) or not payload["messages"]:
            raise ValueError("messages must be a non-empty list")
        # Normalise content parts to text; drop images (text-only evaluation).
        for m in payload["messages"]:
            c = m.get("content")
            if isinstance(c, list):
                m["content"] = "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
        mt = req.get("max_tokens") or req.get("max_completion_tokens") or self.default_max_tokens
        payload["max_tokens"] = int(min(int(mt), self.max_tokens_cap))
        if isinstance(payload.get("temperature"), (int, float)):
            payload["temperature"] = float(min(max(payload["temperature"], 0.0), 2.0))
        payload["model"] = req.get("model") if req.get("model") in self.task_models else self.model
        payload["stream"] = False
        payload["usage"] = {"include": True}
        if self.reasoning is not None and payload["model"] == self.model:
            payload["reasoning"] = self.reasoning
        if self.provider:
            payload["provider"] = self.provider
        return payload

    def forward(self, payload):
        body = json.dumps(payload).encode()
        delay = 2.0
        last = None
        for attempt in range(6):
            req = urllib.request.Request(UPSTREAM, data=body, method="POST", headers={
                "Authorization": "Bearer " + self.api_key, "Content-Type": "application/json",
                "X-Title": "autoresearch harness evaluation"})
            try:
                with self.opener.open(req, timeout=self.request_timeout) as r:
                    data = json.loads(r.read())
                if isinstance(data, dict) and data.get("error"):
                    code = data["error"].get("code")
                    last = (502, data)
                    if code in (429, 500, 502, 503, 504, 408) or code is None:
                        time.sleep(delay + random.random()); delay *= 2
                        continue
                    return last
                if not data.get("choices"):
                    last = (502, {"error": {"message": "provider returned no choices", "raw": str(data)[:500]}})
                    time.sleep(delay); delay *= 2
                    continue
                return 200, data
            except urllib.error.HTTPError as e:
                try:
                    err = json.loads(e.read())
                except Exception:  # noqa: BLE001
                    err = {"error": {"message": str(e)}}
                last = (e.code, err)
                if e.code in (408, 429, 500, 502, 503, 504):
                    time.sleep(delay + random.random()); delay *= 2
                    continue
                return last
            except Exception as e:  # noqa: BLE001 - timeouts, resets
                last = (504, {"error": {"message": f"{type(e).__name__}: {e}"}})
                time.sleep(delay); delay *= 2
        return last


def make_handler(gw: Gateway):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, status, obj):
            raw = json.dumps(obj).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _auth(self):
            got = self.headers.get("Authorization", "") or ("Bearer " + self.headers.get("x-api-key", ""))
            return hmac.compare_digest(got.encode(), ("Bearer " + gw.local_key).encode())

        def _route(self):
            raw = self.path.split("?", 1)[0]
            m = RUN_RE.match(raw)
            if m:
                return m.group(1), m.group(3)
            path = raw
            if path.startswith("/v1/"):
                path = path[3:]
            return "unassigned", path

        def do_GET(self):
            run, path = self._route()
            def model_obj(mid):
                # Valid for both OpenAI and Anthropic clients; every name maps to the campaign model.
                return {"id": mid, "object": "model", "type": "model", "display_name": mid,
                        "created_at": "2025-01-01T00:00:00Z", "created": 1735689600, "owned_by": "gateway"}
            if path.rstrip("/") == "/models":
                names = [gw.model] + ALIASES
                return self._send(200, {"object": "list", "data": [model_obj(m) for m in names],
                                        "has_more": False, "first_id": names[0], "last_id": names[-1]})
            if path.startswith("/models/"):
                return self._send(200, model_obj(path[len("/models/"):]))
            if path == "/usage":
                return self._send(200, gw.usage())
            return self._send(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if not self._auth():
                return self._send(401, {"error": {"message": "bad local key"}})
            run, path = self._route()
            if path.rstrip("/") == "/messages/count_tokens":
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                return self._send(200, {"input_tokens": max(1, len(body) // 4)})
            if path.rstrip("/") == "/messages":
                return self._anthropic(run)
            if path.rstrip("/") != "/chat/completions":
                return self._send(404, {"error": {"message": f"unsupported route {path}"}})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                payload = gw.build_payload(req)
            except (ValueError, json.JSONDecodeError) as e:
                return self._send(400, {"error": {"message": str(e)}})
            rid, why = gw.reserve(run, payload)
            if rid is None:
                return self._send(402, {"error": {"message": why, "type": "insufficient_quota", "code": "insufficient_quota"}})
            t0 = time.time()
            status, data = 599, {"error": {"message": "gateway failure"}}
            try:
                status, data = gw.forward(payload)
            finally:
                usage = data.get("usage") if isinstance(data, dict) else None
                cost = usage.get("cost") if status == 200 and isinstance(usage, dict) else None
                meta = {"status": status, "latency_s": round(time.time() - t0, 2), "model": payload["model"],
                        "prompt_tokens": (usage or {}).get("prompt_tokens"),
                        "completion_tokens": (usage or {}).get("completion_tokens")}
                if status != 200:
                    cost = 0 if status in (400, 401, 403, 404, 422) else None
                gw.settle(rid, cost, meta)
                try:
                    with open(gw.state / "logs" / f"{run}.jsonl", "a") as f:
                        f.write(json.dumps({"t": t0, "status": status, "request": payload,
                                            "response": data}, ensure_ascii=False) + "\n")
                except OSError:
                    pass
            if status != 200:
                return self._send(status if 400 <= status < 600 else 502, data)
            data["model"] = req.get("model") or gw.model
            if req.get("stream"):
                return self._stream(data)
            return self._send(200, data)

        def _anthropic(self, run):
            """Anthropic Messages API pass-through (for CLI coding agents such as Claude Code).

            The model is forced, extended thinking is stripped (campaign policy:
            reasoning off), max_tokens is capped, and the charge is reserved
            before sending. Streaming responses are relayed event by event."""
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            except (ValueError, json.JSONDecodeError) as e:
                return self._send(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(e)}})
            req.pop("thinking", None)
            req["model"] = gw.model
            req["max_tokens"] = int(min(int(req.get("max_tokens") or gw.default_max_tokens), gw.max_tokens_cap))
            sized = {"messages": [req.get("system"), req.get("messages")], "tools": req.get("tools", []),
                     "max_tokens": req["max_tokens"], "model": gw.model}
            rid, why = gw.reserve(run, sized)
            if rid is None:
                return self._send(402, {"type": "error", "error": {"type": "billing_error", "message": why}})
            t0 = time.time()
            usage, status, cost = {}, 599, None
            stream = bool(req.get("stream"))
            body = json.dumps(req).encode()
            headers = {"x-api-key": gw.api_key, "anthropic-version": self.headers.get("anthropic-version", "2023-06-01"),
                       "content-type": "application/json"}
            if self.headers.get("anthropic-beta"):
                headers["anthropic-beta"] = self.headers["anthropic-beta"]
            log_resp = None
            try:
                delay = 2.0
                for attempt in range(5):
                    r = urllib.request.Request(ANTHROPIC_UPSTREAM, data=body, method="POST", headers=headers)
                    try:
                        resp = gw.opener.open(r, timeout=gw.request_timeout)
                        break
                    except urllib.error.HTTPError as e:
                        status = e.code
                        err = e.read()
                        if e.code in (408, 429, 500, 502, 503, 504, 529) and attempt < 4:
                            time.sleep(delay + random.random()); delay *= 2
                            continue
                        cost = 0 if e.code in (400, 401, 403, 404, 422) else None
                        try:
                            log_resp = json.loads(err)
                        except Exception:  # noqa: BLE001
                            log_resp = {"raw": err[:500].decode(errors="replace")}
                        return self._send(e.code, log_resp)
                    except Exception as e:  # noqa: BLE001
                        status = 504
                        if attempt < 4:
                            time.sleep(delay); delay *= 2
                            continue
                        log_resp = {"error": str(e)}
                        return self._send(504, {"type": "error", "error": {"type": "api_error", "message": str(e)}})
                status = 200
                if not stream:
                    data = json.loads(resp.read())
                    usage = data.get("usage") or {}
                    log_resp = data
                    return self._send(200, data)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                text = []
                for line in resp:
                    try:
                        self.wfile.write(line)
                        if line in (b"\n", b"\r\n"):
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    if line.startswith(b"data:"):
                        try:
                            ev = json.loads(line[5:])
                        except json.JSONDecodeError:
                            continue
                        u = (ev.get("message") or {}).get("usage") if ev.get("type") == "message_start" else ev.get("usage")
                        if isinstance(u, dict):
                            usage.update({k: v for k, v in u.items() if v is not None})
                        d = ev.get("delta") or {}
                        if d.get("type") == "text_delta":
                            text.append(d.get("text", ""))
                log_resp = {"streamed": True, "text": "".join(text)[:20000], "usage": usage}
                self.close_connection = True
            finally:
                if status == 200:
                    cost = usage.get("cost")
                    if cost is None and usage:
                        tok_in = sum(int(usage.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
                        cost = float((Decimal(tok_in) * gw.prompt_price + Decimal(int(usage.get("output_tokens") or 0)) * gw.completion_price) / MILLION)
                gw.settle(rid, cost, {"status": status, "latency_s": round(time.time() - t0, 2), "model": gw.model,
                                      "api": "anthropic", "prompt_tokens": usage.get("input_tokens"),
                                      "completion_tokens": usage.get("output_tokens")})
                try:
                    with open(gw.state / "logs" / f"{run}.jsonl", "a") as f:
                        f.write(json.dumps({"t": t0, "status": status, "api": "anthropic", "request": req,
                                            "response": log_resp}, ensure_ascii=False) + "\n")
                except OSError:
                    pass

        def _stream(self, data):
            """Emit a completed response as an OpenAI SSE stream."""
            choice = data["choices"][0]
            msg = choice.get("message", {})
            base = {"id": data.get("id", "gw"), "object": "chat.completion.chunk",
                    "created": data.get("created", int(time.time())), "model": data.get("model")}
            delta = {"role": "assistant", "content": msg.get("content") or ""}
            if msg.get("tool_calls"):
                delta["tool_calls"] = [dict(tc, index=i) for i, tc in enumerate(msg["tool_calls"])]
            chunks = [dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": None}]),
                      dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason", "stop")}],
                           usage=data.get("usage"))]
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                for c in chunks:
                    self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--model", required=True)
    ap.add_argument("--campaign-cap", type=float, required=True)
    ap.add_argument("--prompt-price", type=float, required=True, help="USD per 1M prompt tokens (reservation bound)")
    ap.add_argument("--completion-price", type=float, required=True, help="USD per 1M completion tokens")
    ap.add_argument("--max-tokens-cap", type=int, default=16384)
    ap.add_argument("--reasoning", default=None, help='JSON, e.g. {"enabled": false}')
    ap.add_argument("--provider", default=None, help="JSON OpenRouter provider preferences")
    ap.add_argument("--task-models", default=None, help='JSON {"model": [prompt_price, completion_price]} usable by name')
    ap.add_argument("--env-file", default=str(Path(__file__).resolve().parent.parent.parent / ".env"),
                    help="file with OPENROUTER_API_KEY=... (default: .env next to this repository)")
    a = ap.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key and Path(a.env_file).exists():
        for line in Path(a.env_file).read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"')
    local_key = os.environ.get("GATEWAY_LOCAL_KEY", "sk-local-autoresearch")
    gw = Gateway(key, a.model, a.state, a.campaign_cap, a.prompt_price, a.completion_price,
                 max_tokens_cap=a.max_tokens_cap,
                 reasoning=json.loads(a.reasoning) if a.reasoning else None,
                 provider=json.loads(a.provider) if a.provider else None, local_key=local_key,
                 task_models=json.loads(a.task_models) if a.task_models else None)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(gw))
    srv.daemon_threads = True
    print(json.dumps({"listening": f"http://127.0.0.1:{a.port}", "model": a.model,
                      "spent_so_far": str(gw.total)}), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
