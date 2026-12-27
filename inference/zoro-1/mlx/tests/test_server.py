"""Server flags and request hygiene from the #69 review, over HTTP against a subprocess server."""
import json
import os
import subprocess
import sys
import time
import urllib.error

import pytest

from serve import post, server
from test_decision import REQ, checkpoint  # noqa: F401

CHAT = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "temperature": 0}


def test_defaults_and_memory_report(checkpoint):
    with server(checkpoint, "--mlx-cache-limit-mb", 64) as (base, card):
        post(base + "/chat/completions", CHAT)
        with __import__("urllib.request").request.urlopen(base + "/models") as r:
            after = json.load(r)["data"][0]
    # 64K unless asked: every client (evals, Hermes) gets it, and 128K costs about 4 GB of KV on a small Mac
    assert card["context_length"] == 65536
    assert card["mlx_cache_limit_mb"] == 64
    mem = after["memory_mb"]
    assert set(mem) == {"active", "cache", "peak"} and mem["peak"] > 0


@pytest.mark.parametrize("gate", ["1.5", "-0.1", "nan"])
def test_bad_tool_call_gate_is_refused(checkpoint, gate):
    p = subprocess.run([sys.executable, "-m", "trida_mlx.server", "--model", str(checkpoint), "--port", "1",
                        "--tool-call-gate", gate], capture_output=True, text=True, timeout=60)
    assert p.returncode == 2 and "tool-call-gate" in p.stderr


def test_client_cannot_set_internal_fields(checkpoint):
    # _gate / _banned_ids / _in_think are set by the server itself; a client sending them got a 500 (bad _gate)
    # or a new 1 MB bias array cached for good (each distinct _banned_ids)
    with server(checkpoint) as (base, _):
        r = post(base + "/chat/completions", {**CHAT, "_gate": "x", "_banned_ids": list(range(50)), "_in_think": 1})
        assert r["choices"][0]["message"]["content"] is not None


def test_bad_tool_call_min_prob_is_a_400(checkpoint):
    tools = [{"type": "function", "function": {"name": "now", "parameters": {"type": "object", "properties": {}}}}]
    with server(checkpoint) as (base, _):
        with pytest.raises(urllib.error.HTTPError) as e:
            post(base + "/chat/completions", {**CHAT, "tools": tools, "tool_call_min_prob": 2})
        assert e.value.code == 400


def test_huge_sampling_numbers_are_400_before_streaming_and_zero_top_p_uses_default(checkpoint):
    with server(checkpoint) as (base, _):
        for bad in ({"temperature": 10**400}, {"top_p": 10**400}, {"top_p": -0.1}):
            with pytest.raises(urllib.error.HTTPError) as e:
                post(base + "/chat/completions", {**CHAT, "stream": True, **bad})
            assert e.value.code == 400
        r = post(base + "/chat/completions", {**CHAT, "top_k": 0, "top_p": 0.0})
        assert r["choices"][0]["message"]["content"] is not None


def test_logging_failure_never_breaks_a_request(checkpoint, tmp_path):
    blocker = tmp_path / "logs"
    blocker.write_text("a file where the log directory should be")
    with server(checkpoint, "--log-requests", blocker) as (base, _):
        assert post(base + "/chat/completions", CHAT)["choices"]
        assert "answers" in post(base + "/decide", {"request": REQ})


def test_old_request_logs_are_pruned(checkpoint, tmp_path):
    old, new, other = tmp_path / "20200101-000000-aaaaaa.json", tmp_path / "20990101-000000-bbbbbb.json", tmp_path / "notes.txt"
    for f in (old, new, other):
        f.write_text("{}")
    os.utime(old, (time.time() - 30 * 86400,) * 2)
    with server(checkpoint, "--log-requests", tmp_path, "--log-requests-keep-days", 7):
        pass
    assert not old.exists() and new.exists() and other.exists()


def _post_sse(url, body, timeout=60):
    import urllib.request

    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        events = []
        for raw in response:
            line = raw.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                events.append(json.loads(line[6:]))
        return response.headers, events


def test_streamed_systemone_validates_options_and_logs_wrapped_response(checkpoint, tmp_path):
    expected_legend = {"0": "low", "1": "medium", "2": "high"}
    systemone = {"model": "zoro-1", "state": REQ["state"], "questions": REQ["questions"], "stream": True}
    with server(checkpoint, "--log-requests", tmp_path) as (base, card):
        with pytest.raises(urllib.error.HTTPError) as e:
            _post_sse(base + "/systemone", {**systemone, "trida_mode": "invalid"})
        assert e.value.code == 422
        with pytest.raises(urllib.error.HTTPError) as e:
            _post_sse(base + "/systemone", {**systemone, "temperature": -1})
        assert e.value.code == 422
        with pytest.raises(urllib.error.HTTPError) as e:
            _post_sse(base + "/decide", {"request": REQ, "stream": True, "trida_mode": "invalid"})
        assert e.value.code == 400
        _, events = _post_sse(base + "/systemone", systemone)
        result = next(ev for ev in events if ev["type"] == "result")
        assert result["model"] == card["id"] and "usage" in result
        assert result["answers"]["severity"]["legend"] == expected_legend
        decide_headers, decide_events = _post_sse(base + "/decide", {"request": REQ, "stream": True})
        assert decide_headers["Deprecation"] == "true"
        assert decide_headers["Link"] == '</v1/systemone>; rel="successor-version"'
        decide_result = next(ev for ev in decide_events if ev["type"] == "result")
        assert "usage" in decide_result
        assert "answers" in post(base + "/decide", {"request": REQ, "stream": None})
    logged = [json.loads(p.read_text()) for p in tmp_path.glob("*.json")]
    so_logs = [rec for rec in logged if rec["path"] == "/v1/systemone" and "response" in rec]
    assert len(so_logs) == 1
    assert so_logs[0]["response"]["model"] == card["id"] and "usage" in so_logs[0]["response"]
    assert so_logs[0]["response"]["answers"]["severity"]["legend"] == expected_legend


def test_missing_decision_head_returns_503(checkpoint, tmp_path):
    import shutil

    headless = tmp_path / "no-head"
    shutil.copytree(checkpoint, headless)
    for name in ("decision_head.pt", "decision_head.safetensors", "jev_head.pt", "jev_head.safetensors"):
        (headless / name).unlink(missing_ok=True)
    with server(headless) as (base, card):
        assert card["decision"] is False
        with pytest.raises(urllib.error.HTTPError) as e:
            post(base + "/systemone", {"model": "zoro-1", "state": REQ["state"], "questions": REQ["questions"]})
        assert e.value.code == 503
        assert "detail" in json.loads(e.value.read())
        with pytest.raises(urllib.error.HTTPError) as e:
            post(base + "/decide", {"request": REQ})
        assert e.value.code == 503
        assert e.value.headers["Deprecation"] == "true"
        assert e.value.headers["Link"] == '</v1/systemone>; rel="successor-version"'
        assert "error" in json.loads(e.value.read())
