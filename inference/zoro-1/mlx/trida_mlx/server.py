"""OpenAI-compatible server for on-device Trida (stdlib only: http.server + SSE).

    python -m trida_mlx.server --model ./Trida2.0-4B-mlx-q8 --port 8080
    curl localhost:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"hi"}]}'

Endpoints: GET /v1/models, GET /health, GET /stats, POST /v1/chat/completions,
POST /v1/completions, POST /v1/systemone (typed decisions through the checkpoint's pointer head,
``decision_head.pt`` or ``jev_head.pt``, with optional reasoning first, in TypeSafe's System One API shape; see decision.py and
decide_request.systemone_request), and POST /v1/decide (its deprecated alias, removed in the next release). Chat supports ``tools`` (rendered by the model's chat template,
parsed from ``<tool_call>`` blocks into OpenAI ``tool_calls``), ``stream``, reasoning split
(``message.reasoning_content``), ``stop``, ``seed`` and per-request
``chat_template_kwargs`` (e.g. ``{"enable_thinking": false}``). Extra body field
``trida_mode`` = ``self-spec`` | ``causal`` overrides the server's decode mode.
One device, one stream: requests are serialized.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import pathlib
import queue
import re
import select
import socket
import sys
import threading
from typing import Optional
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .decision import Decider, NO_DECISION_HEAD, validate_decision_options
from .decide_request import (RequestError as DecisionError, is_finite_number, parse as parse_decision,
                             short_repr, systemone_request, systemone_response)
from .decode import DecodeStats, SamplingParams
from .engine import Engine, IncrementalDetokenizer
from .parsing import StreamSplitter, parse_tool_calls, split_reasoning, to_openai_tool_calls

ENGINE: Engine = None  # set in main()
DECIDER: Optional[Decider] = None  # set when the checkpoint has a pointer head (decision_head.pt or jev_head.pt)
DEFAULTS: dict = {}
_DECIDE_HEADERS = {"Deprecation": "true", "Link": '</v1/systemone>; rel="successor-version"'}


def _sampling(body: dict) -> SamplingParams:
    t = body.get("temperature", DEFAULTS["temperature"])
    if t is not None and not is_finite_number(t):
        raise BadRequest(f"temperature must be a finite number, got {short_repr(t)}")
    top_p = body.get("top_p")
    if top_p is not None and (not is_finite_number(top_p) or not 0 <= top_p <= 1):
        raise BadRequest(f"top_p must be a finite number in [0, 1], got {short_repr(top_p)}")
    return SamplingParams(
        temperature=float(t if t is not None else DEFAULTS["temperature"]),
        top_k=int(body.get("top_k") or DEFAULTS["top_k"]),
        top_p=float(top_p or DEFAULTS["top_p"]),
        seed=body.get("seed"),
        banned=tuple(body.get("_banned_ids") or ()),
        gate=tuple(tuple(g) for g in (body.get("_gate") or ())),
        gate_log=[] if body.get("_gate") else None,
    )


def _image_source(part: dict):
    """The image reference of an OpenAI / Responses / plain content part, or None."""
    if not isinstance(part, dict):
        return None
    t = part.get("type")
    if t in ("image_url", "input_image") or "image_url" in part:
        u = part.get("image_url")
        return u.get("url") if isinstance(u, dict) else u
    if t == "image" or "image" in part:
        u = part.get("image")
        return u.get("url") if isinstance(u, dict) else u
    return None


def _check_image_source(src, allow_local: bool):
    """Refuses a local path unless --allow-local-images: a client must not have the server open its owner's files.
    The message is the same whether or not the file exists."""
    if isinstance(src, str) and (src.startswith(("data:", "http://", "https://")) or allow_local):
        return
    raise BadRequest("an image must be a data: or http(s) URL (local paths need --allow-local-images)")


def _host_name(host: Optional[str]) -> str:
    """The name in a Host header, without the port or IPv6 brackets."""
    host = (host or "").strip().lower()
    return host[1:].split("]")[0] if host.startswith("[") else host.split(":")[0]


def _origin(value: str) -> str:
    """An --allow-origin value as browsers send it: scheme://host[:port], lowercase, no trailing slash."""
    origin = value.rstrip("/").lower()
    if not re.fullmatch(r"[a-z][a-z0-9+.-]*://[^/\s*?#@]+", origin):
        raise argparse.ArgumentTypeError(f"{value!r} is not an origin such as http://localhost:3000")
    return origin


def _is_loopback(host: str) -> bool:
    try:
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _content(content, images: Optional[list]):
    """Template content for one message. With ``images`` (a list to append sources to) image
    parts stay as ``{"type": "image"}`` items so the chat template emits its vision
    placeholder; without it they become a short text marker (no vision encoder)."""
    if content is None:
        return ""
    if not isinstance(content, list):
        return str(content)
    items, has_image = [], False
    for p in content:
        src = _image_source(p)
        if src is not None:
            if images is not None:
                images.append(src)
                items.append({"type": "image"})
                has_image = True
            else:
                items.append({"type": "text", "text": "[image omitted: this model has no vision encoder]"})
        elif isinstance(p, dict) and "text" in p:
            items.append({"type": "text", "text": p.get("text") or ""})
    if not has_image:
        return "".join(i["text"] for i in items)
    return items


def _normalize_messages(messages: list, vision: bool = False):
    """OpenAI -> the Trida (Qwen3.5) chat template's contract. Returns (messages, image_sources).
    * text parts joined; image parts kept as template image items (in order) when ``vision``
    * ``developer`` -> ``system``; all leading system messages merged into one; a system message
      later in the conversation (harness nudges, compaction notes) becomes a user turn, because
      the template only accepts a system message first (images in system messages are dropped)
    * assistant ``tool_calls[].function.arguments`` as dicts (the template iterates them)
    """
    out, sys_parts, seen_non_system, images = [], [], False, []
    for m in messages:
        m = dict(m)
        role = m.get("role")
        if role == "developer":
            role = m["role"] = "system"
        if role in ("system", "assistant"):
            c = _content(m.get("content"), None)
            m["content"] = c if isinstance(c, str) else ""
        else:
            m["content"] = _content(m.get("content"), images if vision else None)
        if role == "system":
            if not seen_non_system:
                sys_parts.append(m["content"])
                continue
            m = {"role": "user", "content": f"[System note]\n{m['content']}"}
        seen_non_system = True
        if role == "assistant":
            if isinstance(m.get("reasoning"), str) and not isinstance(m.get("reasoning_content"), str):
                m["reasoning_content"] = m["reasoning"]
            if m.get("tool_calls"):
                tcs = []
                for tc in m["tool_calls"]:
                    fn = dict(tc.get("function", tc))
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args) if args.strip() else {}
                        except Exception:
                            args = {"_raw": args}
                    fn["arguments"] = args if isinstance(args, dict) else {"value": args}
                    tcs.append({"type": "function", "id": tc.get("id"), "function": fn})
                m["tool_calls"] = tcs
        out.append(m)
    if sys_parts:
        out.insert(0, {"role": "system", "content": "\n\n".join(p for p in sys_parts if p)})
    return out, images


def _thinking(body: dict) -> bool:
    kw = body.get("chat_template_kwargs") or {}
    if "enable_thinking" in kw:
        return bool(kw["enable_thinking"])
    if "enable_thinking" in body:
        return bool(body["enable_thinking"])
    eff = body.get("reasoning_effort")
    if eff is None and isinstance(body.get("reasoning"), dict):
        eff = body["reasoning"].get("effort")
    if isinstance(eff, str) and eff.lower() in ("none", "off", "disabled", "minimal"):
        return False
    return DEFAULTS["enable_thinking"]


def _strip_data_urls(obj):
    """Copy of a request body with base64 image data replaced by its size (keeps logs small)."""
    if isinstance(obj, dict):
        return {k: _strip_data_urls(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip_data_urls(v) for v in obj]
    if isinstance(obj, str) and obj.startswith("data:") and len(obj) > 200:
        return f"{obj[:40]}… ({len(obj)} chars)"
    return obj


class ContextOverflow(Exception):
    pass


class BadRequest(Exception):
    pass


class SystemOneInvalid(Exception):
    """A /v1/systemone request System One would refuse: 422 with its {"detail": [...]} body."""


class _StopMatcher:
    def __init__(self, stops):
        self.stops = [s for s in ([stops] if isinstance(stops, str) else (stops or [])) if s]
        self.text = ""

    def check(self, full_text: str):
        """Returns index to cut the full text at, or None."""
        for s in self.stops:
            i = full_text.find(s)
            if i >= 0:
                return i
        return None


class _Job:
    def __init__(self, prompt, body, max_tokens, sampling, want_progress):
        self.prompt, self.body, self.max_tokens = prompt, body, max_tokens
        self.sampling, self.want_progress = sampling, want_progress
        self.out: queue.Queue = queue.Queue()
        self.cancelled = False

    def run(self):
        """Runs on the worker thread (the only thread that touches MLX)."""
        body = self.body
        stop = _StopMatcher(body.get("stop"))
        stats = DecodeStats()
        text = ""
        detok = IncrementalDetokenizer(ENGINE.tokenizer)
        progress = (lambda done, total: self.out.put(("progress", done, total))) if self.want_progress else None
        sp = self.sampling
        produced: list = []
        cancelled = lambda: self.cancelled
        gen = ENGINE.generate_ids(self.prompt, max_tokens=self.max_tokens, sampling=sp,
                                  mode=body.get("trida_mode"), stats=stats, progress=progress,
                                  cancelled=cancelled)
        try:
            for ids in gen:
                produced.extend(ids)
                if self.cancelled:
                    stats.finish_reason = "cancelled"
                    break
                d = detok.add(ids)
                if not d:
                    continue
                cut = stop.check(text + d) if stop.stops else None
                if cut is not None:
                    d = (text + d)[len(text):cut] if cut >= len(text) else ""
                    text += d
                    if d:
                        self.out.put(("delta", d))
                    stats.finish_reason = "stop"
                    break
                text += d
                self.out.put(("delta", d))
        finally:
            gen.close()
        # Loop guard fired while the model was still thinking: close the thinking and let it answer with what
        # it has (instead of an empty reply), within the rest of the budget.
        if (stats.finish_reason == "repetition" and body.get("_in_think") and "</think>" not in text
                and not self.cancelled):
            forced = ("\n\n(I keep going in circles, so I will stop thinking here and answer with what I have.)"
                      "\n</think>\n\n")
            self.out.put(("delta", forced))
            text += forced
            sys.stderr.write("[trida-mlx] loop guard stopped the thinking; answering from it\n")
            rest = max(1, min(self.max_tokens - stats.new_tokens, 8192))
            stats2 = DecodeStats()
            detok2 = IncrementalDetokenizer(ENGINE.tokenizer)
            gen2 = ENGINE.generate_ids(self.prompt + produced + ENGINE.encode(forced), max_tokens=rest, sampling=sp,
                                       mode=body.get("trida_mode"), stats=stats2, cancelled=cancelled)
            try:
                for ids in gen2:
                    if self.cancelled:
                        stats2.finish_reason = "cancelled"
                        break
                    d = detok2.add(ids)
                    if d:
                        text += d
                        self.out.put(("delta", d))
            finally:
                gen2.close()
            stats.new_tokens += stats2.new_tokens
            stats.forwards += stats2.forwards
            stats.decode_s += stats2.decode_s + stats2.prefill_s
            stats.finish_reason = "repetition" if stats2.finish_reason == "repetition" else stats2.finish_reason
            if stats2.finish_reason != "cancelled":
                stats.loop_stopped_thinking = True
        if sp.gate_log:
            stats.gate_blocked = sorted({p for p, _ in sp.gate_log}, reverse=True)[:8]
            sys.stderr.write(f"[trida-mlx] tool-call gate blocked <tool_call> {len(sp.gate_log)}x, raw p up to "
                             f"{stats.gate_blocked[0]:.3f} (gate {sp.gate_log[0][1]})\n")
        d = stats.as_dict()
        sys.stderr.write(f"[trida-mlx] prompt {d['prompt_tokens']} (cached {d['reused_tokens']}, prefill "
                         f"{d['prefill_s']:.1f}s) -> {d['new_tokens']} tok @ {d['decode_tok_s']} tok/s, "
                         f"{d['tokens_per_forward']} tok/fwd [{d['finish_reason']}]\n")
        self.out.put(("done", stats))


class _Cancelled(Exception):
    pass


class _FnJob:
    """Runs ``fn(emit)`` on the worker thread; ``emit(kind, payload)`` streams events to the handler.
    A client that goes away sets ``cancelled``; the next emit then stops the work."""

    def __init__(self, fn):
        self.fn = fn
        self.out: queue.Queue = queue.Queue()
        self.cancelled = False

    def emit(self, kind, payload):
        if self.cancelled:
            raise _Cancelled()
        self.out.put(("event", kind, payload))

    def run(self):
        try:
            self.out.put(("done", self.fn(self.emit)))
        except _Cancelled:
            self.out.put(("done", None))
        except (DecisionError, ValueError) as e:
            self.out.put(("error", BadRequest(str(e))))


class _Worker(threading.Thread):
    """MLX streams are per-thread, so the model is loaded and every forward runs on this one
    thread; HTTP handler threads only render/tokenize and relay deltas."""

    def __init__(self, engine_kwargs: dict):
        super().__init__(daemon=True, name="trida-mlx-worker")
        self.engine_kwargs = engine_kwargs
        self.jobs: queue.Queue = queue.Queue()
        self.ready = threading.Event()
        self.error = None

    def submit(self, job: "_Job"):
        self.jobs.put(job)

    def run(self):
        global ENGINE, DECIDER
        try:
            ENGINE = Engine(**self.engine_kwargs)
            ENGINE.warmup()
            DECIDER = Decider.load(ENGINE, DEFAULTS.get("decision_text_temperature"),
                                   DEFAULTS.get("decision_image_temperature"),
                                   context_length=DEFAULTS["context_length"],
                                   cache_mb=DEFAULTS.get("decision_cache_mb", 1024),
                                   reasoning_token_limit=DEFAULTS.get("reasoning_token_limit", 4096))
        except BaseException as e:  # noqa: BLE001
            self.error = e
            self.ready.set()
            return
        self.ready.set()
        while True:
            job = self.jobs.get()
            if job.cancelled:
                job.out.put(("done", None if isinstance(job, _FnJob) else DecodeStats(finish_reason="cancelled")))
                continue
            try:
                job.run()
            except BaseException as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                job.out.put(("error", e))


WORKER: "_Worker" = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quieter
        sys.stderr.write("[trida-mlx] " + (fmt % args) + "\n")

    # -- helpers ----------------------------------------------------------------
    def _refused(self) -> bool:
        """Answers 403 to a request a web page may have sent. Any page the user visits can reach 127.0.0.1, so a
        browser's Origin must be one given with --allow-origin. On a loopback address the Host must be loopback too:
        a site can point its own name at 127.0.0.1, and its requests then carry no foreign Origin."""
        origin = self.headers.get("Origin")
        if origin is not None and origin not in DEFAULTS["allow_origins"]:
            why = "requests from web pages are refused; start the server with --allow-origin to allow a site"
        elif _is_loopback(self.server.server_address[0]) and not self._local_host():
            why = "this server only answers requests to localhost; start it with --allow-host to allow another name"
        else:
            return False
        self.close_connection = True     # the body, if any, was not read
        self._json(403, {"error": {"message": why, "type": "forbidden"}})
        return True

    def _local_host(self) -> bool:
        name = _host_name(self.headers.get("Host"))
        return _is_loopback(name) or name in DEFAULTS["allow_hosts"]

    def _cors(self):
        # the allowed value itself, not the caller's copy of it
        allowed = next((o for o in DEFAULTS["allow_origins"] if o == self.headers.get("Origin")), None)
        if allowed is not None:
            self.send_header("Access-Control-Allow-Origin", allowed)
            self.send_header("Vary", "Origin")

    def _json(self, code: int, obj: dict, headers: Optional[dict] = None):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _sse_start(self, headers: Optional[dict] = None):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self._cors()
        self.end_headers()
        self.close_connection = True

    def _sse(self, obj):
        payload = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
        self.wfile.write(f"data: {payload}\n\n".encode())
        self.wfile.flush()

    def do_OPTIONS(self):
        if self._refused():
            return
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _model_card(self):
        ctx = DEFAULTS["context_length"]
        return {"id": DEFAULTS["served_name"], "object": "model", "owned_by": "trillionlabs", "created": 0,
                "context_length": ctx, "max_model_len": ctx, "root": str(ENGINE.path),
                "supports_vision": ENGINE.supports_vision,
                "input_modalities": ["text", "image"] if ENGINE.supports_vision else ["text"],
                "decision": DECIDER is not None,
                # generation guards this server runs with (record them with eval / speedrun results)
                "loop_guard": bool(DEFAULTS.get("loop_guard")), "tool_call_gate": DEFAULTS.get("tool_call_gate", 0.0),
                "decision_cache": {"max_bytes": DECIDER.cache_bytes} if DECIDER else None,
                "mlx_cache_limit_mb": DEFAULTS.get("mlx_cache_limit_mb"),
                "memory_mb": _memory_mb(),
                "decision_temperatures": ({k: DECIDER.temps[k] for k in ("text", "image")} if DECIDER else None)}

    def do_GET(self):
        if self._refused():
            return
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/v1/models", "/models"):
            return self._json(200, {"object": "list", "data": [self._model_card()]})
        if path.startswith(("/v1/models/", "/models/")):
            return self._json(200, self._model_card())
        if path in ("/health", "/v1/health", ""):
            return self._json(200, {"status": "ok", "mode": ENGINE.mode})
        if path == "/stats":
            return self._json(200, {"last": ENGINE.last_stats, "cache_slots": ENGINE.cached_tokens()})
        self._json(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self):
        if self._refused():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception as e:
            return self._json(400, {"error": {"message": f"bad json: {e}"}})
        if isinstance(body, dict):
            # _banned_ids, _gate, _in_think: set by the handlers below, never by a client
            body = {k: v for k, v in body.items() if not str(k).startswith("_")}
        route = self.path.split("?")[0].rstrip("/")
        self._log_record = None
        if DEFAULTS.get("log_requests"):
            import pathlib
            d = pathlib.Path(DEFAULTS["log_requests"])
            self._log_path = d / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.json"
            self._log_record = {"path": route, "body": _strip_data_urls(body)}
            try:
                d.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            self._write_log()
        try:
            if route in ("/v1/chat/completions", "/chat/completions"):
                return self._chat(body)
            if route in ("/v1/systemone", "/systemone"):
                return self._systemone(body)
            if route in ("/v1/decide", "/decide"):
                return self._decide(body)
            if route in ("/v1/completions", "/completions"):
                return self._completion(body)
            return self._json(404, {"error": {"message": f"no route {self.path}"}})
        except SystemOneInvalid as e:
            return self._json(422, {"detail": [{"loc": ["body"], "msg": str(e), "type": "value_error"}]})
        except BadRequest as e:
            return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        except ContextOverflow as e:
            return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error",
                                              "param": "messages", "code": "context_length_exceeded"}})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            try:
                self._json(500, {"error": {"message": f"{type(e).__name__}: {e}"}})
            except Exception:
                pass

    # -- generation core --------------------------------------------------------
    @staticmethod
    def _budget(prompt: list, body: dict) -> int:
        ctx = DEFAULTS["context_length"]
        if len(prompt) >= ctx:
            raise ContextOverflow(
                f"This model's maximum context length is {ctx} tokens. However, your messages resulted in "
                f"{len(prompt)} tokens. Please reduce the length of the messages.")
        want = int(body.get("max_completion_tokens") or body.get("max_tokens") or DEFAULTS["max_tokens"])
        return max(1, min(want, ctx - len(prompt)))

    def _client_gone(self) -> bool:
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except BlockingIOError:
            return False
        except OSError:
            return True

    def _run(self, prompt: list, body: dict, sampling: SamplingParams, on_delta, keepalive=None):
        """Generate on the MLX worker thread; call on_delta(text) here per decoded delta.
        Returns (full_text, stats). A client disconnect cancels the generation."""
        max_tokens = self._budget(prompt, body)
        job = _Job(prompt, body, max_tokens, sampling, want_progress=keepalive is not None)
        WORKER.submit(job)
        text = ""
        next_check = 0.0
        try:
            while True:
                if time.monotonic() >= next_check:
                    if self._client_gone():
                        self.close_connection = True
                        raise ConnectionResetError("client disconnected")
                    next_check = time.monotonic() + 0.05
                try:
                    kind, *val = job.out.get(timeout=0.05)
                except queue.Empty:
                    continue
                if kind == "delta":
                    text += val[0]
                    on_delta(val[0])
                elif kind == "progress":
                    keepalive(*val)
                elif kind == "error":
                    raise val[0]
                elif kind == "done":
                    return text, val[0]
        except BaseException:
            job.cancelled = True
            raise

    def _write_log(self):
        try:
            self._log_path.write_text(json.dumps(self._log_record, ensure_ascii=False, indent=1))
        except Exception:  # noqa: BLE001 - logging must never break a request
            pass

    def _log_response(self, raw: str, content: str, reasoning: str, calls: list, stats: DecodeStats):
        """With --log-requests: add the model's raw output (before tool-call parsing) and what
        it was parsed into to the request's log file, so format failures can be inspected."""
        if getattr(self, "_log_record", None) is None:
            return
        self._log_record["response"] = {"raw": raw, "content": content, "reasoning": reasoning,
                                        "tool_calls": calls, "stats": stats.as_dict()}
        self._write_log()

    def _usage(self, stats: DecodeStats):
        return {"prompt_tokens": stats.prompt_tokens, "completion_tokens": stats.new_tokens,
                "total_tokens": stats.prompt_tokens + stats.new_tokens,
                "prompt_tokens_details": {"cached_tokens": stats.reused_tokens},
                "trida": stats.as_dict()}

    def _chat(self, body: dict):
        messages, image_srcs = _normalize_messages(body.get("messages") or [], vision=ENGINE.supports_vision)
        tools = body.get("tools") or None
        # tool_choice "none" (OpenAI semantics): the tools stay in the prompt, so the prompt cache still
        # matches the turns that may call them, but <tool_call> can never be generated.
        no_calls = body.get("tool_choice") == "none"
        tc = ENGINE.tokenizer.convert_tokens_to_ids("<tool_call>") if tools else None
        if isinstance(tc, int) and tc >= 0:
            if no_calls:
                body["_banned_ids"] = [tc]
            else:
                # a tool call only where the model is reasonably sure of it (see SamplingParams.gate)
                thr = body.get("tool_call_min_prob", DEFAULTS.get("tool_call_gate", 0.0))
                try:
                    thr = _probability(thr)
                except (TypeError, ValueError) as e:
                    raise BadRequest(f"tool_call_min_prob: {e}")
                if thr > 0:
                    body["_gate"] = [(tc, thr)]
        kw = {k: v for k, v in (body.get("chat_template_kwargs") or {}).items() if k != "enable_thinking"}
        prompt_text = ENGINE.render(messages, tools=tools, enable_thinking=_thinking(body), **kw)
        for src in image_srcs:
            _check_image_source(src, DEFAULTS["allow_local_images"])
        try:
            images = [ENGINE.add_image(src) for src in image_srcs]
        except Exception as e:  # noqa: BLE001
            raise BadRequest(f"could not load image: {type(e).__name__}: {e}")
        prompt = ENGINE.encode(prompt_text, images)
        self._budget(prompt, body)  # 400 before any streaming starts
        sp = _sampling(body)
        started_in_think = prompt_text.rstrip().endswith("<think>")
        body["_in_think"] = started_in_think
        rid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())
        model = body.get("model") or DEFAULTS["served_name"]

        if not body.get("stream"):
            text, stats = self._run(prompt, body, sp, lambda d: None)
            truncated = stats.finish_reason in ("length", "repetition")
            reasoning, content = split_reasoning(text, started_in_think)
            calls = []
            if tools and not no_calls:
                content, calls = parse_tool_calls(content, tools, truncated=truncated)
            self._log_response(text, content, reasoning, calls, stats)
            msg = {"role": "assistant", "content": content or (None if calls else "")}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if calls:
                msg["tool_calls"] = to_openai_tool_calls(calls)
            finish = "length" if truncated else "tool_calls" if calls else stats.finish_reason
            return self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": model,
                                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                                    "usage": self._usage(stats)})

        self._sse_start()
        splitter = StreamSplitter(started_in_think, parse_tools=bool(tools) and not no_calls)

        def chunk(delta: dict, finish=None, **extra):
            obj = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            obj.update(extra)
            self._sse(obj)

        def emit(parts):
            for kind, t in parts:
                chunk({"reasoning_content": t} if kind == "reasoning" else {"content": t})

        def keepalive(done, total):
            self.wfile.write(f": prefill {done}/{total}\n\n".encode())
            self.wfile.flush()

        chunk({"role": "assistant", "content": ""})
        raw, stats = self._run(prompt, body, sp, lambda d: emit(splitter.feed(d)), keepalive=keepalive)
        truncated = stats.finish_reason in ("length", "repetition")
        rest, calls = splitter.finish(tools if not no_calls else None, truncated=truncated)
        emit(rest)
        if getattr(self, "_log_record", None) is not None:
            r, c = split_reasoning(raw, started_in_think)
            self._log_response(raw, parse_tool_calls(c, tools)[0] if tools else c, r, calls, stats)
        if calls:
            tcs = to_openai_tool_calls(calls)
            chunk({"tool_calls": [dict(tc, index=i) for i, tc in enumerate(tcs)]})
        finish = "length" if truncated else "tool_calls" if calls else stats.finish_reason
        chunk({}, finish)
        if (body.get("stream_options") or {}).get("include_usage", True):
            self._sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                       "choices": [], "usage": self._usage(stats)})
        self._sse("[DONE]")

    def _systemone(self, body: dict):
        """System One's {"state", "model", "questions"} body; the extensions are /v1/decide's options."""
        if DECIDER is None:
            return self._json(503, {"detail": [{"loc": ["body"], "msg": NO_DECISION_HEAD, "type": "server_error"}]})
        try:
            request, opts = systemone_request(body, extensions=("threshold", "trida_mode", "stream"),
                                              auto_reasoning=True,
                                              reasoning_token_limit=getattr(DECIDER, "reasoning_token_limit", 4096))
            parse_decision(request)
        except DecisionError as error:
            raise SystemOneInvalid(str(error)) from error
        return self._run_decision(request, opts, invalid=SystemOneInvalid,
                                  wrap=lambda result: systemone_response(result, DEFAULTS["served_name"]))

    def _decide(self, body: dict):
        """Deprecated: the SGLang envelope plus optional auto reasoning and SSE progress (use /v1/systemone)."""
        if DECIDER is None:
            return self._json(503, {"error": {"message": NO_DECISION_HEAD, "type": "service_unavailable"}},
                              _DECIDE_HEADERS)
        if not isinstance(body, dict) or "request" not in body:
            raise BadRequest('body must be {"request": {...}, "reasoning"?: bool | "auto"}')
        try:
            parse_decision(body["request"])
        except DecisionError as error:
            raise BadRequest(str(error)) from error
        return self._run_decision(body["request"], body, invalid=BadRequest, headers=_DECIDE_HEADERS)

    def _run_decision(self, request: dict, opts: dict, invalid=BadRequest, wrap=None, headers=None):
        stream = opts.get("stream")
        if stream is not None and not isinstance(stream, bool):
            raise invalid("stream must be a boolean")
        try:
            clean = validate_decision_options(
                opts, reasoning_token_limit=getattr(DECIDER, "reasoning_token_limit", 4096))
        except DecisionError as error:
            raise invalid(str(error)) from error
        wrap = wrap or (lambda result: result)
        kw = dict(reasoning=clean.get("reasoning", False), threshold=clean.get("threshold", 0.7),
                  max_reasoning_tokens=clean.get("max_reasoning_tokens"),
                  temperature=clean.get("temperature"), mode=clean.get("trida_mode"))
        job = _FnJob(lambda emit: DECIDER.decide(request, on_event=emit, **kw))
        WORKER.submit(job)
        if not opts.get("stream"):
            while True:
                kind, *val = job.out.get()
                if kind == "error":
                    if isinstance(val[0], (BadRequest, DecisionError)):   # _FnJob turns them into BadRequest
                        raise invalid(str(val[0])) from val[0]
                    raise val[0]
                if kind == "done":
                    response = wrap(val[0])
                    if getattr(self, "_log_record", None) is not None:
                        self._log_record["response"] = response
                        self._write_log()
                    return self._json(200, response, headers)
        self._sse_start(headers)
        try:
            while True:
                kind, *val = job.out.get()
                if kind == "error":
                    self._sse({"type": "error", "message": str(val[0])})
                    break
                if kind == "done":
                    if val[0] is not None and getattr(self, "_log_record", None) is not None:
                        self._log_record["response"] = wrap(val[0])
                        self._write_log()
                    break
                ev, payload = val
                if ev == "piece":
                    self._sse({"type": "reasoning", "text": payload})
                else:
                    self._sse({"type": ev, **(wrap(payload) if ev == "result" else payload)})
            self._sse("[DONE]")
        except BaseException:
            job.cancelled = True
            raise

    def _completion(self, body: dict):
        prompt_text = body.get("prompt") or ""
        if isinstance(prompt_text, list):
            prompt_text = prompt_text[0]
        rid, created = f"cmpl-{uuid.uuid4().hex[:24]}", int(time.time())
        model = body.get("model") or DEFAULTS["served_name"]
        prompt = ENGINE.encode(prompt_text)
        self._budget(prompt, body)
        sp = _sampling(body)
        if not body.get("stream"):
            text, stats = self._run(prompt, body, sp, lambda d: None)
            return self._json(200, {"id": rid, "object": "text_completion", "created": created, "model": model,
                                    "choices": [{"index": 0, "text": text, "finish_reason": stats.finish_reason}],
                                    "usage": self._usage(stats)})
        self._sse_start()
        _, stats = self._run(prompt, body, sp, lambda d: self._sse(
            {"id": rid, "object": "text_completion", "created": created, "model": model,
             "choices": [{"index": 0, "text": d, "finish_reason": None}]}))
        self._sse({"id": rid, "object": "text_completion", "created": created, "model": model,
                   "choices": [{"index": 0, "text": "", "finish_reason": stats.finish_reason}],
                   "usage": self._usage(stats)})
        self._sse("[DONE]")


def _probability(x):
    """A probability in [0, 1] (argparse type and per-request check)."""
    try:
        p = float(x)
    except OverflowError as e:
        raise ValueError(f"must be a probability in [0, 1], got {short_repr(x)}") from e
    if not 0.0 <= p <= 1.0:          # also rejects nan
        raise ValueError(f"must be a probability in [0, 1], got {short_repr(x)}")
    return p


_probability.__name__ = "probability"   # argparse names the type in its error message


def _memory_mb():
    import mlx.core as mx
    mb = lambda b: round(b / 2**20, 1)   # noqa: E731
    return {"active": mb(mx.get_active_memory()), "cache": mb(mx.get_cache_memory()), "peak": mb(mx.get_peak_memory())}


def _prune_logs(directory, keep_days):
    """Delete request logs (the <date>-<time>-<id>.json files this server writes) older than keep_days."""
    import pathlib
    import re
    cutoff = time.time() - keep_days * 86400
    for f in pathlib.Path(directory).glob("*.json"):
        try:
            if re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{6}\.json", f.name) and f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError:
            pass


def main(argv=None):
    global WORKER
    ap = argparse.ArgumentParser(description="OpenAI-compatible on-device Trida server (MLX)")
    ap.add_argument("--model", default="trillionlabs/Trida2.0-4B",
                    help="HF id or local dir (raw checkpoint or convert.py output)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--allow-origin", action="append", default=[], type=_origin, metavar="ORIGIN",
                    help="let web pages of this origin call the server, e.g. http://localhost:3000 (repeatable); "
                         "requests from any other page are refused")
    ap.add_argument("--allow-host", action="append", default=[], type=_host_name, metavar="NAME",
                    help="on a loopback address, also answer requests made to this host name, e.g. "
                         "host.docker.internal for a container on this machine (repeatable)")
    ap.add_argument("--allow-local-images", action="store_true",
                    help="accept local file paths as images; anyone who can call the server can then have it open "
                         "image files on this machine")
    ap.add_argument("--mode", default="self-spec", choices=["self-spec", "causal"])
    ap.add_argument("--gen-block", type=int, default=None, help="N tokens per self-spec step (canvas 2N-1); default 4 (fastest on Apple Silicon)")
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--no-prompt-cache", action="store_true")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=8192, help="default output budget (capped by context)")
    ap.add_argument("--context-length", type=int, default=65536,
                    help="advertised + enforced context window (Hermes needs >= 64000; Zoro-1 Chat passes its own)")
    ap.add_argument("--served-model-name", default=None,
                    help="model id in /v1/models and responses (default: the model folder or repo name, lowercased)")
    ap.add_argument("--tool-call-gate", type=_probability, default=0.0, metavar="P",
                    help="allow <tool_call> only where its raw (temperature-1) probability is >= P; off by default "
                         "(Zoro-1 Chat starts the server with 0.7); per request: tool_call_min_prob")
    ap.add_argument("--loop-guard", action="store_true",
                    help="stop replies that loop (one block repeated 6+ times, or mostly repeated 16-token phrases); "
                         "a loop while thinking closes the thinking and answers. Off by default so evals and "
                         "speedrun runs decode unguarded; Zoro-1 Chat turns it on")
    ap.add_argument("--log-requests", default=None, metavar="DIR",
                    help="dump every POST body and reply as JSON (debugging). Holds whole chats, file contents and "
                         "tool output in plain text")
    ap.add_argument("--log-requests-keep-days", type=float, default=7, metavar="D",
                    help="at start, delete request logs older than D days (0 keeps them all)")
    ap.add_argument("--mlx-cache-limit-mb", type=float, default=None, metavar="MB",
                    help="cap MLX's buffer cache (freed buffers kept for reuse); default: MLX's own limit")
    ap.add_argument("--max-image-pixels", type=int, default=1024 * 1024,
                    help="resize budget per image (every 32x32 px = 1 LM token; 1024*1024 -> <=1024 tokens)")
    ap.add_argument("--cache-slots", type=int, default=3,
                    help="conversations whose prompt cache is kept (main loop + side requests)")
    ap.add_argument("--no-think", action="store_true", help="default enable_thinking=false")
    ap.add_argument("--no-fused-gdn", action="store_true")
    ap.add_argument("--reasoning-token-limit", type=int, default=4096,
                    help="maximum decision reasoning budget (1-8192; default: 4096)")
    ap.add_argument("--decision-cache-mb", type=float, default=1024,
                    help="decision state cache budget in MiB; 0 disables cross-request reuse")
    ap.add_argument("--decision-text-temperature", type=float, default=None,
                    help="divide the pointer head's logits by this for text decisions (default: the checkpoint's "
                         "temperature.json, else 1.52 from the Zoro-1 card)")
    ap.add_argument("--decision-image-temperature", type=float, default=None,
                    help="the same for requests with an image (default: temperature.json, else 1.0 = uncalibrated)")
    a = ap.parse_args(argv)
    if not a.served_model_name:
        a.served_model_name = pathlib.Path(a.model.rstrip("/")).name.lower() or "trida-mlx"
    if a.mlx_cache_limit_mb is not None:
        import mlx.core as mx
        mx.set_cache_limit(int(a.mlx_cache_limit_mb * 1024 * 1024))
    if a.log_requests and a.log_requests_keep_days > 0:
        _prune_logs(a.log_requests, a.log_requests_keep_days)
    from . import decode as _decode
    _decode._Emitter.loop_guard = a.loop_guard
    DEFAULTS.update(temperature=a.temperature, top_k=a.top_k, top_p=a.top_p, max_tokens=a.max_tokens,
                    enable_thinking=not a.no_think, context_length=a.context_length,
                    served_name=a.served_model_name, log_requests=a.log_requests,
                    decision_cache_mb=a.decision_cache_mb, reasoning_token_limit=a.reasoning_token_limit,
                    decision_text_temperature=a.decision_text_temperature,
                    decision_image_temperature=a.decision_image_temperature,
                    tool_call_gate=a.tool_call_gate, loop_guard=a.loop_guard,
                    mlx_cache_limit_mb=a.mlx_cache_limit_mb,
                    allow_origins=frozenset(a.allow_origin), allow_hosts=frozenset(a.allow_host),
                    allow_local_images=a.allow_local_images)
    print(f"[trida-mlx] loading {a.model} ...", flush=True)
    WORKER = _Worker(dict(model=a.model, mode=a.mode, gen_block=a.gen_block, prefill_chunk=a.prefill_chunk,
                          prompt_cache=not a.no_prompt_cache, fused_gdn=not a.no_fused_gdn,
                          cache_slots=a.cache_slots, max_image_pixels=a.max_image_pixels))
    WORKER.start()
    WORKER.ready.wait()
    if WORKER.error is not None:
        raise WORKER.error
    print(f"[trida-mlx] ready in {ENGINE.load_s:.1f}s  mode={a.mode} N={ENGINE.n} mask_id={ENGINE.mask_id} "
          f"eos={sorted(ENGINE.eos_ids)} ctx={a.context_length} vision={ENGINE.supports_vision} "
          f"decision={'yes (T text %.2f, image %.2f)' % (DECIDER.temps['text'], DECIDER.temps['image']) if DECIDER else 'no (no decision head file)'} "
          f"model={a.served_model_name!r}  ->  "
          f"http://{a.host}:{a.port}/v1", flush=True)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
