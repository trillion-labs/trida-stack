# Copyright 2026 Trillion Labs
# SPDX-License-Identifier: Apache-2.0
"""serve_diffusion.sh dry runs: CPU only, no GPU, no network, no vLLM install.

Each test runs the launcher with bash against a stub `vllm` that prints the argv and environment it was
exec'd with instead of starting a server. The environment is built from scratch, so a SERVE_HOST or API key
exported on the machine running the tests never leaks in.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parent / "serve_diffusion.sh"
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="serve_diffusion.sh needs bash")

STUB_VLLM = """#!/bin/sh
exec "$STUB_PY" -I -c 'import json, os, sys; print(json.dumps({"argv": sys.argv[1:], "env": dict(os.environ)}))' "$@"
"""
MODES = ("self-spec", "causal", "diffusion")


class Run:
    def __init__(self, proc):
        self.returncode, self.stdout, self.stderr = proc.returncode, proc.stdout, proc.stderr
        last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        self.rec = json.loads(last) if last.startswith("{") else None

    @property
    def launched(self):
        return self.rec is not None

    @property
    def argv(self):
        return self.rec["argv"]

    @property
    def env(self):
        return self.rec["env"]

    def opt(self, flag):
        assert self.argv.count(flag) == 1, f"{flag} must appear once in {self.argv}"
        return self.argv[self.argv.index(flag) + 1]


@pytest.fixture
def launch(tmp_path):
    stub = tmp_path / "bin" / "vllm"
    stub.parent.mkdir()
    stub.write_text(STUB_VLLM)
    stub.chmod(0o755)

    def run(**env):
        full_env = {"PATH": f"{stub.parent}:/usr/bin:/bin", "HOME": str(tmp_path), "STUB_PY": sys.executable, **env}
        return Run(subprocess.run([BASH, str(LAUNCHER)], env=full_env, cwd=tmp_path,
                                  capture_output=True, text=True, timeout=60))

    return run


@pytest.mark.parametrize("mode", MODES)
def test_listens_on_loopback_by_default(launch, mode):
    r = launch(MODE=mode)
    assert r.returncode == 0, r.stderr
    assert r.argv[:2] == ["serve", "trillionlabs/Zoro-1"]
    assert r.opt("--host") == "127.0.0.1" and r.opt("--port") == "8000"
    assert "VLLM_API_KEY" not in r.env  # no key needed on loopback


def test_host_env_is_ignored(launch):
    r = launch(HOST="0.0.0.0")  # some shells export HOST=<hostname>
    assert r.returncode == 0, r.stderr
    assert r.opt("--host") == "127.0.0.1"


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.2", "localhost", "::1"])
def test_loopback_needs_no_key(launch, host):
    r = launch(SERVE_HOST=host)
    assert r.returncode == 0, r.stderr
    assert r.opt("--host") == host


@pytest.mark.parametrize("key", [{}, {"API_KEY": ""}, {"VLLM_API_KEY": ""}])  # vLLM takes an empty key as none
@pytest.mark.parametrize("host", ["0.0.0.0", "::", "10.1.2.3", "gpu-box", "127.0.0.1.example.com"])
def test_non_loopback_without_a_key_is_refused(launch, host, key):
    r = launch(SERVE_HOST=host, **key)
    assert r.returncode == 2 and not r.launched
    assert "API_KEY" in r.stderr


@pytest.mark.parametrize("host", ["--api-key", "0.0.0.0 --api-key", " "])
def test_malformed_host_is_refused(launch, host):
    r = launch(SERVE_HOST=host, API_KEY="sk-test")
    assert r.returncode == 2 and not r.launched
    assert "SERVE_HOST" in r.stderr


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("host", ["0.0.0.0", "127.0.0.1"])
def test_key_reaches_vllm_through_its_environment_only(launch, tmp_path, host, mode):
    log = tmp_path / "server.log"
    r = launch(MODE=mode, SERVE_HOST=host, API_KEY="sk-test-123", LOG=str(log))
    assert r.returncode == 0, r.stderr
    assert r.opt("--host") == host
    assert r.env["VLLM_API_KEY"] == "sk-test-123"  # vLLM 0.27: api_server.py build_app
    assert "API_KEY" not in r.env
    assert not [a for a in r.argv if "sk-test-123" in a or a == "--api-key"]
    printed = "\n".join(line for line in r.stdout.splitlines() if not line.startswith("{")) + r.stderr
    assert "sk-test-123" not in printed


def test_vllm_api_key_works_as_the_key(launch):
    r = launch(SERVE_HOST="0.0.0.0", VLLM_API_KEY="sk-native")  # vLLM's own variable
    assert r.returncode == 0, r.stderr
    assert r.env["VLLM_API_KEY"] == "sk-native"
    r = launch(SERVE_HOST="0.0.0.0", VLLM_API_KEY="sk-native", API_KEY="sk-ours")
    assert r.env["VLLM_API_KEY"] == "sk-ours"


@pytest.mark.parametrize("key", [" ", "two words", "tab\there", "ключ"])
def test_unusable_key_is_refused_without_printing_it(launch, key):
    r = launch(SERVE_HOST="0.0.0.0", API_KEY=key)
    assert r.returncode == 2 and not r.launched
    assert "API_KEY must be" in r.stderr
    assert not key.strip() or key not in r.stderr


def test_non_loopback_says_what_the_key_does_not_cover(launch):
    r = launch(SERVE_HOST="0.0.0.0", API_KEY="sk-test")
    assert "/invocations" in r.stderr
    assert "/invocations" not in launch().stderr


@pytest.mark.parametrize("name", ["API_KEY", "VLLM_API_KEY"])
def test_a_key_on_loopback_is_announced(launch, name):
    # A key exported for something else also turns authentication on, and chat.py / eval.py send none.
    r = launch(**{name: "sk-test"})
    assert r.returncode == 0, r.stderr
    assert "Authorization: Bearer" in r.stderr and "sk-test" not in r.stderr
    assert launch().stderr == ""
