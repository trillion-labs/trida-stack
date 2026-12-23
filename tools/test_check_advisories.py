"""check_advisories.py: what counts as a finding.

Package exceptions apply only to the advisory and aliases they name (called in-process), and
--grype runs the script the way the workflows do, on a report written to a temp dir. The grype
package name is made up, so no entry in docs/supply-chain/exceptions.md can cover it.
"""

import importlib.util
import json
import pathlib
import subprocess
import sys

SCRIPT = pathlib.Path(__file__).with_name("check_advisories.py")
PKG = "trida-test-not-a-real-package"

spec = importlib.util.spec_from_file_location("check_advisories", SCRIPT)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def test_one_exception_does_not_cover_another_advisory(tmp_path, monkeypatch, capsys):
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"dependencies": [{"name": "example", "vulns": [
        {"id": "old", "aliases": ["old-alias"]}, {"id": "new", "aliases": []}]}]}))
    monkeypatch.setattr(gate, "load_exceptions", lambda: ({"old-alias": {}}, []))
    monkeypatch.setattr(sys, "argv", ["check_advisories", "--pip-audit", str(audit)])
    assert gate.main() == 1
    assert "example: new" in capsys.readouterr().out


def test_alias_exception_covers_same_advisory(tmp_path, monkeypatch):
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"dependencies": [{"name": "example", "vulns": [
        {"id": "primary", "aliases": ["alias"]}]}]}))
    monkeypatch.setattr(gate, "load_exceptions", lambda: ({"alias": {}}, []))
    monkeypatch.setattr(sys, "argv", ["check_advisories", "--pip-audit", str(audit)])
    assert gate.main() == 0


def _pip_audit(tmp_path, payload):
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(payload))
    return gate.findings_from_pip_audit(audit)


def test_pip_audit_collects_id_and_aliases(tmp_path):
    payload = {"dependencies": [{"name": "example", "vulns": [
        {"id": "PYSEC-1", "aliases": ["CVE-1", "GHSA-1"]}]}]}
    assert _pip_audit(tmp_path, payload) == [({"PYSEC-1", "CVE-1", "GHSA-1"}, "example")]


def test_pip_audit_missing_name_and_aliases(tmp_path):
    payload = {"dependencies": [{"vulns": [{"id": "PYSEC-2"}]}]}
    assert _pip_audit(tmp_path, payload) == [({"PYSEC-2"}, "?")]


def test_pip_audit_no_vulns_or_dependencies(tmp_path):
    assert _pip_audit(tmp_path, {"dependencies": [{"name": "clean", "vulns": []}, {"name": "bare"}]}) == []
    assert _pip_audit(tmp_path, {"dependencies": []}) == []
    assert _pip_audit(tmp_path, {}) == []


def _match(vid: str) -> dict:
    return {
        "vulnerability": {"id": vid},
        "artifact": {"name": PKG, "version": "1.0"},
        "relatedVulnerabilities": [],
    }


def _run(tmp_path: pathlib.Path, report: dict) -> subprocess.CompletedProcess:
    path = tmp_path / "grype.json"
    path.write_text(json.dumps(report))
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--grype", str(path)], capture_output=True, text=True
    )


def test_an_unexcepted_match_fails(tmp_path):
    r = _run(tmp_path, {"matches": [_match("GHSA-test-0001")], "ignoredMatches": []})
    assert r.returncode != 0
    assert PKG in r.stdout + r.stderr


def test_a_match_grype_was_told_to_ignore_still_fails(tmp_path):
    # A .grype.yaml `ignore:` rule moves a match into ignoredMatches. Suppressions belong in
    # exceptions.md (reason, approver, expiry), so an ignored match is still a finding.
    r = _run(tmp_path, {"matches": [], "ignoredMatches": [_match("GHSA-test-0002")]})
    assert r.returncode != 0
    assert PKG in r.stdout + r.stderr
