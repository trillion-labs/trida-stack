#!/usr/bin/env python3
"""Round-robin router in front of N Trida replica servers (data-parallel throughput).

An OpenAI client points at ONE base_url, so this fans `/v1/completions` and `/v1/chat/completions`
requests across the per-GPU replicas started by `serve_trida_openai.py`. Blocking (GPU-bound)
generate on each replica is serialized there; the router just distributes concurrent requests
round-robin, failing over to another replica on errors, 5xx, 408/429, or non-JSON 2xx,
and returning other 4xx responses as-is without retrying.

Usage:
    python router.py --port 8000 --upstreams http://localhost:8001,http://localhost:8002,...

ROUTER_FORCE_SAMPLING (optional): a JSON object whose fields overwrite every request's sampling settings, e.g.
    '{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0}'
Used to run all benchmarks under one sampling setting regardless of what each client sends. Unset: bodies pass through.

ROUTER_CAPTURE_EMPTY (optional): a file path. Every chat completion whose reply has neither text nor a tool call is
appended there as one JSON line (time, replica, the full response, the request). The response "id" is the replica's
request id: a replica serving with --log-requests logs the raw generated text under it, i.e. what the model wrote
before the tool-call and reasoning parsers dropped it (benchmark/agentic/empty_replies.py joins the two).
"""
import argparse
import asyncio
import json
import os
import threading
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

# 408 (Request Timeout) and 429 (Too Many Requests) can be per-replica transient conditions;
# all other 4xx responses indicate a client/request error and are returned as-is without retrying.
RETRYABLE_4XX = {408, 429}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--upstreams", required=True, help="comma-separated base URLs of replica servers")
    p.add_argument("--timeout", type=float, default=1200.0)
    return p.parse_args()


def build_app(upstreams, timeout, health_interval=10.0):
    rr = 0
    lock = threading.Lock()
    client = httpx.AsyncClient(timeout=timeout)
    app = FastAPI()
    # A wedged replica (scheduler stuck, socket still open) never errors, so failover alone can't
    # catch it: every request routed there hangs until the client times out. Poll /health and skip
    # replicas that don't answer; if none answer, fall back to trying all of them.
    healthy = set(upstreams)

    async def health_loop():
        async with httpx.AsyncClient(timeout=5.0) as hc:
            while True:
                for up in upstreams:
                    try:
                        ok = (await hc.get(f"{up}/health")).status_code == 200
                    except Exception:
                        ok = False
                    if ok and up not in healthy:
                        print(f"[router] {up} healthy again", flush=True)
                        healthy.add(up)
                    elif not ok and up in healthy:
                        print(f"[router] {up} failed health check; skipping it", flush=True)
                        healthy.discard(up)
                await asyncio.sleep(health_interval)

    @app.on_event("startup")
    async def start_health_loop():
        asyncio.create_task(health_loop())

    def ordered_upstreams():
        nonlocal rr
        good = [u for u in upstreams if u in healthy]
        bad = [u for u in upstreams if u not in healthy]
        with lock:
            idx = rr
            rr += 1
        if good:
            g = idx % len(good)
            good = good[g:] + good[:g]
        if bad:
            b = idx % len(bad)
            bad = bad[b:] + bad[:b]
        return good + bad

    @app.get("/v1/models")
    async def models():
        r = await client.get(f"{upstreams[0]}/v1/models")
        return JSONResponse(r.json(), status_code=r.status_code)

    @app.get("/health")
    async def health():
        return {"status": "ok", "upstreams": upstreams, "healthy": sorted(healthy)}

    force = json.loads(os.environ.get("ROUTER_FORCE_SAMPLING") or "{}")
    if force:
        print(f"[router] forcing sampling params on every request: {force}", flush=True)

    capture = os.environ.get("ROUTER_CAPTURE_EMPTY")
    if capture:
        print(f"[router] recording replies with neither text nor a tool call to {capture}", flush=True)

    def capture_if_empty(path, up, body, resp):
        if not capture or path != "/v1/chat/completions":
            return
        try:
            msg = resp["choices"][0]["message"]
        except Exception:
            return
        if not isinstance(msg, dict) or (msg.get("content") or "").strip() or msg.get("tool_calls"):
            return
        try:
            req = json.loads(body)
        except Exception:
            req = None
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "upstream": up, "response": resp, "request": req}
        try:  # a diagnostic: it must never affect the reply
            with open(capture, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[router] could not record an empty reply: {e}", flush=True)

    async def proxy(path: str, body: bytes):
        if force:
            try:
                d = json.loads(body)
                d.update(force)
                body = json.dumps(d).encode()
            except Exception:
                pass
        last_err = None
        # Try each replica at most once, healthy ones first and rotated round-robin. Return
        # non-retryable 4xx responses as-is; fail over on errors, 5xx, 408/429, or non-JSON 2xx.
        for up in ordered_upstreams():
            try:
                r = await client.post(f"{up}{path}", content=body,
                                      headers={"content-type": "application/json"})
            except Exception as e:  # connection refused / timeout / dead replica
                last_err = f"{up}: {e}"
                continue
            if 400 <= r.status_code < 500 and r.status_code not in RETRYABLE_4XX:
                return Response(
                    content=r.content,
                    status_code=r.status_code,
                    media_type=r.headers.get("content-type"),
                )
            if r.status_code // 100 != 2:
                last_err = f"{up}: HTTP {r.status_code}"
                continue
            try:
                resp = r.json()
            except Exception as e:  # 2xx but not JSON
                last_err = f"{up}: bad JSON ({e})"
                continue
            capture_if_empty(path, up, body, resp)
            return JSONResponse(resp, status_code=200)
        return JSONResponse({"error": {"message": f"all upstreams failed: {last_err}"}},
                            status_code=502)

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await proxy("/v1/completions", await request.body())

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        return await proxy("/v1/chat/completions", await request.body())

    return app


if __name__ == "__main__":
    import uvicorn

    args = parse_args()
    ups = [u.strip().rstrip("/") for u in args.upstreams.split(",") if u.strip()]
    uvicorn.run(build_app(ups, args.timeout), host=args.host, port=args.port, log_level="warning")
