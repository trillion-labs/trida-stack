"""Who may call the local server, and what an image source may open. Any page in the user's browser can reach
127.0.0.1, so a browser's Origin is refused unless the user allowed it."""
import argparse
import http.client
import json
import sys
import urllib.parse
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from serve import server  # noqa: E402
from test_decision import checkpoint  # noqa: E402,F401
from test_server import CHAT  # noqa: E402

EVIL = "https://evil.example"


def call(base, method="GET", path="/v1/models", body=None, **headers):
    conn = http.client.HTTPConnection(urllib.parse.urlsplit(base).netloc, timeout=60)
    conn.request(method, path, json.dumps(body) if body is not None else None,
                 {k.replace("_", "-"): v for k, v in headers.items()})
    r = conn.getresponse()
    data = r.read()
    conn.close()
    return r, data


def test_other_sites_are_refused(checkpoint):
    with server(checkpoint) as (base, _):
        for method, path, body in (("GET", "/v1/models", None), ("POST", "/v1/chat/completions", CHAT),
                                   ("POST", "/v1/decide", {}), ("OPTIONS", "/v1/chat/completions", None)):
            for origin in (EVIL, "null", "http://localhost:3000"):
                r, _ = call(base, method, path, body, Origin=origin, Content_Type="text/plain")
                assert r.status == 403, (method, path, origin)
                assert r.getheader("Access-Control-Allow-Origin") is None
        # a site whose name was re-pointed at 127.0.0.1 sends its own name as Host
        for host in ("evil.example", "evil.example:8080", "127.0.0.1.evil.example"):
            assert call(base, Host=host)[0].status == 403, host


def test_programs_on_this_mac_still_work(checkpoint):
    port = None
    with server(checkpoint) as (base, _):
        port = urllib.parse.urlsplit(base).port
        for host in (f"127.0.0.1:{port}", f"localhost:{port}", "LOCALHOST", f"[::1]:{port}"):
            r, _ = call(base, Host=host)
            assert r.status == 200 and r.getheader("Access-Control-Allow-Origin") is None, host


def test_an_allowed_origin_gets_cors_headers(checkpoint):
    ui = "http://localhost:3000"
    with server(checkpoint, "--allow-origin", ui) as (base, _):
        r, _ = call(base, "OPTIONS", "/v1/chat/completions", Origin=ui)
        assert r.status == 204 and r.getheader("Access-Control-Allow-Origin") == ui and r.getheader("Vary") == "Origin"
        r, _ = call(base, "POST", "/v1/chat/completions", {**CHAT, "stream": True}, Origin=ui)
        assert r.status == 200 and r.getheader("Access-Control-Allow-Origin") == ui
        assert call(base, Origin=EVIL)[0].status == 403


def test_an_allowed_host_name(checkpoint):
    with server(checkpoint, "--allow-host", "Host.Docker.Internal") as (base, _):
        assert call(base, Host="host.docker.internal:8080")[0].status == 200
        assert call(base, Host="evil.example")[0].status == 403
        assert call(base, Host="host.docker.internal", Origin=EVIL)[0].status == 403


@pytest.mark.parametrize("value, ok", [("http://localhost:3000/", True), ("HTTPS://UI.example", True), ("*", False),
                                       ("localhost:3000", False), ("http://a.example/path", False), ("null", False)])
def test_allow_origin_values(value, ok):
    from trida_mlx.server import _origin
    if ok:
        assert _origin(value) == value.rstrip("/").lower()
    else:
        with pytest.raises(argparse.ArgumentTypeError):
            _origin(value)


def test_image_sources(tmp_path):
    from trida_mlx.server import BadRequest, _check_image_source
    secret = tmp_path / "photo.png"
    secret.write_bytes(b"x")
    messages = set()
    for src in (str(secret), f"file://{secret}", str(tmp_path / "missing.png"), "FILE:///etc/hosts", "photo.png",
                "ftp://host/x.png", None, 5):
        with pytest.raises(BadRequest) as e:
            _check_image_source(src, allow_local=False)
        messages.add(str(e.value))
    assert len(messages) == 1, "the reply must not reveal which files exist"
    for src in ("data:image/png;base64,AAAA", "https://example.com/a.png", "http://example.com/a.png"):
        _check_image_source(src, allow_local=False)
    _check_image_source(str(secret), allow_local=True)
    _check_image_source(f"file://{secret}", allow_local=True)
