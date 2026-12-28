"""CPU tests for the benchmark router. No GPU, no external network."""
import asyncio
import importlib.util
import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROUTER_PATH = Path(__file__).resolve().with_name("router.py")


def _load_router():
    spec = importlib.util.spec_from_file_location("benchmark_serving_router", ROUTER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeReplica:
    def __init__(self, routes):
        self.routes = routes
        self.lock = threading.Lock()
        self.counts = {}
        replica = self

        class Handler(BaseHTTPRequestHandler):
            def _handle(self):
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                with replica.lock:
                    replica.counts[self.path] = replica.counts.get(self.path, 0) + 1
                default = (200, b'{"status":"ok"}', "application/json", 0.0) if self.path == "/health" else (
                    404, b'{"error":{"message":"not found"}}', "application/json", 0.0
                )
                status, body, content_type, delay = replica.routes.get(self.path, default)
                if delay:
                    time.sleep(delay)
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._handle()

            def do_POST(self):
                self._handle()

            def log_message(self, format, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def post_count(self, path="/v1/chat/completions"):
        with self.lock:
            return self.counts.get(path, 0)


@contextmanager
def _replicas(*route_maps):
    servers = [_FakeReplica(routes).start() for routes in route_maps]
    try:
        yield servers
    finally:
        for server in servers:
            server.stop()


def _ok(name, delay=0.0):
    payload = json.dumps({"id": name, "choices": [{"message": {"content": "hi"}}]}).encode()
    return (200, payload, "application/json", delay)


def _err(status, body, content_type="application/json"):
    if isinstance(body, str):
        body = body.encode()
    return (status, body, content_type, 0.0)


def _require_deps():
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("fastapi")
    return httpx


def test_concurrent_failover_has_no_502():
    httpx = _require_deps()
    router = _load_router()

    with _replicas(
        {"/v1/chat/completions": _err(500, '{"error":"boom"}')},
        {"/v1/chat/completions": _ok("good", delay=0.005)},
    ) as servers:
        app = router.build_app([s.url for s in servers], timeout=5.0)

        async def run():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://router") as client:
                statuses = []
                for _ in range(4):
                    replies = await asyncio.gather(*[
                        client.post("/v1/chat/completions", json={"model": "m", "messages": []})
                        for _ in range(16)
                    ])
                    statuses.extend(r.status_code for r in replies)
                return statuses

        statuses = asyncio.run(run())
        assert statuses == [200] * 64
        assert servers[0].post_count() <= 64
        assert servers[1].post_count() == 64


def test_4xx_json_returned_without_retry():
    httpx = _require_deps()
    router = _load_router()
    err_body = '{"error": {"message": "prompt too long"}}'

    with _replicas(
        {"/v1/chat/completions": _err(400, err_body)},
        {"/v1/chat/completions": _err(400, err_body)},
    ) as servers:
        app = router.build_app([s.url for s in servers], timeout=5.0)

        async def run():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://router") as client:
                return await client.post("/v1/chat/completions", json={"model": "m", "messages": []})

        reply = asyncio.run(run())
        assert reply.status_code == 400
        assert reply.json() == {"error": {"message": "prompt too long"}}
        assert sum(s.post_count() for s in servers) == 1


def test_4xx_plain_text_returned_without_retry():
    httpx = _require_deps()
    router = _load_router()

    with _replicas(
        {"/v1/chat/completions": _err(400, "bad request text", content_type="text/plain")},
        {"/v1/chat/completions": _err(400, "bad request text", content_type="text/plain")},
    ) as servers:
        app = router.build_app([s.url for s in servers], timeout=5.0)

        async def run():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://router") as client:
                return await client.post("/v1/chat/completions", json={"model": "m", "messages": []})

        reply = asyncio.run(run())
        assert reply.status_code == 400
        assert reply.text == "bad request text"
        assert sum(s.post_count() for s in servers) == 1


@pytest.mark.parametrize("status", [408, 429])
def test_retryable_4xx_fails_over(status):
    httpx = _require_deps()
    router = _load_router()

    with _replicas(
        {"/v1/chat/completions": _err(status, f'{{"error":"http {status}"}}')},
        {"/v1/chat/completions": _ok("good")},
    ) as servers:
        app = router.build_app([s.url for s in servers], timeout=5.0)

        async def run():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://router") as client:
                return [
                    await client.post("/v1/chat/completions", json={"model": "m", "messages": []})
                    for _ in range(2)
                ]

        replies = asyncio.run(run())
        assert [r.status_code for r in replies] == [200, 200]
        assert servers[0].post_count() == 1
        assert servers[1].post_count() == 2


def test_even_round_robin_when_all_healthy():
    httpx = _require_deps()
    router = _load_router()

    with _replicas(
        {"/v1/chat/completions": _ok("r0")},
        {"/v1/chat/completions": _ok("r1")},
        {"/v1/chat/completions": _ok("r2")},
    ) as servers:
        app = router.build_app([s.url for s in servers], timeout=5.0)

        async def run():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://router") as client:
                return [
                    await client.post("/v1/chat/completions", json={"model": "m", "messages": []})
                    for _ in range(12)
                ]

        replies = asyncio.run(run())
        assert [r.status_code for r in replies] == [200] * 12
        assert [s.post_count() for s in servers] == [4, 4, 4]


def test_healthy_replicas_tried_first():
    _require_deps()
    TestClient = pytest.importorskip("fastapi.testclient").TestClient
    router = _load_router()

    with _replicas(
        {
            "/health": _err(503, '{"status":"down"}'),
            "/v1/chat/completions": _err(500, '{"error":"down"}'),
        },
        {
            "/health": (200, b'{"status":"ok"}', "application/json", 0.0),
            "/v1/chat/completions": _ok("healthy"),
        },
    ) as servers:
        app = router.build_app([s.url for s in servers], timeout=5.0, health_interval=0.05)
        with TestClient(app) as client:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                healthy = client.get("/health").json()["healthy"]
                if healthy == [servers[1].url]:
                    break
                time.sleep(0.02)
            assert client.get("/health").json()["healthy"] == [servers[1].url]

            replies = [
                client.post("/v1/chat/completions", json={"model": "m", "messages": []})
                for _ in range(6)
            ]
        assert [r.status_code for r in replies] == [200] * 6
        assert servers[0].post_count() == 0
        assert servers[1].post_count() == 6


def test_all_upstreams_fail_returns_502_after_one_try_each():
    httpx = _require_deps()
    router = _load_router()

    with _replicas(
        {"/v1/chat/completions": _err(500, '{"error":"s0"}')},
        {"/v1/chat/completions": _err(500, '{"error":"s1"}')},
    ) as servers:
        app = router.build_app([s.url for s in servers], timeout=5.0)

        async def run():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://router") as client:
                return await client.post("/v1/chat/completions", json={"model": "m", "messages": []})

        reply = asyncio.run(run())
        assert reply.status_code == 502
        assert [s.post_count() for s in servers] == [1, 1]
