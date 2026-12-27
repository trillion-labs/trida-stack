"""check_advisories.py: what counts as a finding.

Package exceptions apply only to the advisory and aliases they name, and only to the package
they name (called in-process); a report path that is missing or empty fails; and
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
    monkeypatch.setattr(gate, "load_exceptions", lambda: ({"old-alias": {"component": "example"}}, []))
    monkeypatch.setattr(sys, "argv", ["check_advisories", "--pip-audit", str(audit)])
    assert gate.main() == 1
    assert "example: new" in capsys.readouterr().out


def test_alias_exception_covers_same_advisory(tmp_path, monkeypatch):
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"dependencies": [{"name": "example", "vulns": [
        {"id": "primary", "aliases": ["alias"]}]}]}))
    monkeypatch.setattr(gate, "load_exceptions", lambda: ({"alias": {"component": "example"}}, []))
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


def test_exception_for_another_package_does_not_cover_the_same_advisory(tmp_path, monkeypatch, capsys):
    # A mitigation written for one package (and one environment) says nothing about another
    # package that happens to carry the same advisory id.
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"dependencies": [{"name": "other-pkg", "vulns": [
        {"id": "shared", "aliases": []}]}]}))
    monkeypatch.setattr(gate, "load_exceptions", lambda: ({"shared": {"component": "example"}}, []))
    monkeypatch.setattr(sys, "argv", ["check_advisories", "--pip-audit", str(audit)])
    assert gate.main() == 1
    assert "other-pkg: shared" in capsys.readouterr().out


def test_component_match_ignores_case_and_separators(tmp_path, monkeypatch):
    # grype reports "PyYAML", pip-audit "pyyaml"; PEP 503 normalisation makes them one package.
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"dependencies": [{"name": "Some_Pkg.x", "vulns": [
        {"id": "adv", "aliases": []}]}]}))
    monkeypatch.setattr(gate, "load_exceptions", lambda: ({"adv": {"component": "some-pkg-x"}}, []))
    monkeypatch.setattr(sys, "argv", ["check_advisories", "--pip-audit", str(audit)])
    assert gate.main() == 0


def test_a_missing_or_empty_report_fails(tmp_path):
    # A scan that could not run writes no report; reading that as "no findings" is a silent pass.
    empty = tmp_path / "empty.json"
    empty.write_text("")
    for flag, path in [("--grype", tmp_path / "missing.json"), ("--pip-audit", tmp_path / "missing.json"),
                       ("--grype", empty)]:
        r = subprocess.run([sys.executable, str(SCRIPT), flag, str(path)], capture_output=True, text=True)
        assert r.returncode != 0, (flag, path, r.stdout)
        assert "no report" in r.stdout + r.stderr


def test_a_grype_report_without_a_matches_list_fails(tmp_path):
    # grype writes "matches": [] for a clean scan, so null or no key at all is not a clean scan.
    for report in ({"matches": None}, {}):
        r = _run(tmp_path, report)
        assert r.returncode != 0, (report, r.stdout)
        assert "no 'matches' list" in r.stdout + r.stderr
    r = _run(tmp_path, {"matches": []})
    assert "no 'matches' list" not in r.stdout + r.stderr


def test_grype_handles_null_related_vulnerabilities(tmp_path):
    report = tmp_path / "grype.json"
    report.write_text(json.dumps({
        "matches": [
            {
                "vulnerability": {"id": "GHSA-null-rel"},
                "artifact": {"name": PKG},
                "relatedVulnerabilities": None,
            }
        ],
    }))
    assert gate.findings_from_grype(report) == [({"GHSA-null-rel"}, PKG)]


def test_expires_timestamp_fails_validation(tmp_path, monkeypatch):
    md = tmp_path / "exceptions.md"
    md.write_text("""```yaml
- id: X-2
  component: example
  status: not_affected
  reason: r
  approver: a
  expires: 2027-03-31T00:00:00Z
```
""")
    monkeypatch.setattr(gate, "EXCEPTIONS", md)
    _, problems = gate.load_exceptions()
    assert any("expires" in p and "X-2" in p for p in problems), problems


def test_expires_that_is_not_a_date_fails(tmp_path, monkeypatch):
    # A quoted date is a string, which the expiry check used to skip: it never expired.
    md = tmp_path / "exceptions.md"
    md.write_text("""```yaml
- id: X-1
  component: example
  status: not_affected
  reason: r
  approver: a
  expires: "2020-01-01"
```
""")
    monkeypatch.setattr(gate, "EXCEPTIONS", md)
    _, problems = gate.load_exceptions()
    assert any("expires" in p and "X-1" in p for p in problems), problems


def test_findings_from_grype_collects_matches_related_ids_and_ignored(tmp_path):
    report = tmp_path / "grype.json"
    report.write_text(json.dumps({
        "matches": [
            {
                "vulnerability": {"id": "GHSA-main-1"},
                "artifact": {"name": "pkg-a"},
                "relatedVulnerabilities": [{"id": "CVE-2026-0001"}, {"id": "PYSEC-2026-1"}],
            }
        ],
        "ignoredMatches": [
            {
                "vulnerability": {"id": "GHSA-ign-2"},
                "artifact": {"name": "pkg-b"},
                "relatedVulnerabilities": [],
            }
        ],
    }))
    assert gate.findings_from_grype(report) == [
        ({"GHSA-main-1", "CVE-2026-0001", "PYSEC-2026-1"}, "pkg-a"),
        ({"GHSA-ign-2"}, "pkg-b"),
    ]

    report.write_text(json.dumps({"matches": [_match("GHSA-null-3")], "ignoredMatches": None}))
    assert gate.findings_from_grype(report) == [({"GHSA-null-3"}, PKG)]
