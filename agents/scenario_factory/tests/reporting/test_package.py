# © Artur Czarnecki. All rights reserved.

"""Portable package: replay from the package alone, tampering, binding and leaks."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from agents.scenario_factory.engineering.tree_digest import generated_tree_digest
from agents.scenario_factory.intake.masking import Masker, masking
from agents.scenario_factory.reporting import (
    DemonstrationTerms,
    PackageExportRefused,
    PackageSource,
    PocPackage,
    build_package,
    verify_package,
)
from agents.scenario_factory.reporting.verify_bundle import leak_findings, sha256, tree_digest
from agents.scenario_factory.tests.reporting.support import (
    OTHER_TENANT,
    SCOPE,
    TREE,
    Approvals,
    World,
    world,
)


@pytest.fixture
def ref1(tmp_path: Path) -> World:
    return world(tmp_path)


@pytest.fixture
def package(ref1: World) -> PocPackage:
    return build_package(SCOPE, ref1.package_request(), approvals=Approvals())


def _written(package: PocPackage, tmp_path: Path) -> Path:
    destination = tmp_path / "package-out"
    package.write(destination)
    return destination


def _verify(root: Path, digest: str, tenant: str = SCOPE.tenant_id) -> tuple[str, ...]:
    return verify_package(root, tenant_id=tenant, bundle_digest=digest)


def _reseal(root: Path, **changes: object) -> str:
    """Edit the manifest and return its new digest, as a forger would."""
    manifest = json.loads((root / "manifest.json").read_bytes())
    content = json.dumps({**manifest, **changes}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    (root / "manifest.json").write_bytes(content)
    return sha256(content)


def test_package_is_deterministic(ref1: World) -> None:
    first = build_package(SCOPE, ref1.package_request(), approvals=Approvals())
    second = build_package(SCOPE, ref1.package_request(), approvals=Approvals())
    assert first == second


def test_offline_tree_digest_matches_the_engineering_digest(ref1: World) -> None:
    assert tree_digest(TREE) == generated_tree_digest(ref1.package_root)


def test_replay_from_the_package_alone(ref1: World, package: PocPackage, tmp_path: Path) -> None:
    root = _written(package, tmp_path)
    shutil.rmtree(ref1.package_root)
    done = subprocess.run(
        [sys.executable, "-I", "verify.py", ".", "--tenant", SCOPE.tenant_id, "--digest", package.digest],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (done.returncode, done.stdout) == (0, "VERIFIED (NOT PRODUCTION)\n")


@pytest.mark.parametrize("change", ["changed", "missing", "extra", "extra_directory"])
def test_tampered_entry_is_detected(package: PocPackage, tmp_path: Path, change: str) -> None:
    root = _written(package, tmp_path)
    target = root / "fixtures" / "match.json"
    if change == "changed":
        target.write_bytes(b'{"invoice":"INV-2"}')
    elif change == "missing":
        target.unlink()
    elif change == "extra":
        (root / "fixtures" / "added.json").write_bytes(b"{}")
    else:
        (root / "added").mkdir()
    assert _verify(root, package.digest)


def test_deeply_nested_input_is_a_finding_and_not_a_crash(package: PocPackage, tmp_path: Path) -> None:
    root = _written(package, tmp_path)
    nested = b"[" * 200_000
    (root / "manifest.json").write_bytes(nested)
    assert any("malformed" in finding for finding in _verify(root, sha256(nested)))


@pytest.mark.parametrize("path", ["../outside.txt", "/outside.txt", "fixtures\\..\\x", "C:/outside.txt"])
def test_path_leaving_the_package_is_detected(package: PocPackage, tmp_path: Path, path: str) -> None:
    root = _written(package, tmp_path)
    files = json.loads((root / "manifest.json").read_bytes())["files"]
    digest = _reseal(root, files=[*files, {"path": path, "sha256": sha256(b""), "size": 0}])
    assert any("leaves the package" in finding for finding in _verify(root, digest))


@pytest.mark.parametrize("label", ["", "PRODUCTION"])
def test_removed_label_breaks_verification(package: PocPackage, tmp_path: Path, label: str) -> None:
    root = _written(package, tmp_path)
    digest = _reseal(root, label=label)
    assert any("label is missing" in finding for finding in _verify(root, digest))


def test_changed_tenant_breaks_verification(package: PocPackage, tmp_path: Path) -> None:
    root = _written(package, tmp_path)
    assert _verify(root, package.digest, OTHER_TENANT.tenant_id)
    digest = _reseal(root, tenant_id=OTHER_TENANT.tenant_id)
    findings = _verify(root, digest, OTHER_TENANT.tenant_id)
    assert any("records/run_result.json: another tenant" == finding for finding in findings)


def test_resealed_package_fails_against_the_stated_digest(package: PocPackage, tmp_path: Path) -> None:
    root = _written(package, tmp_path)
    _reseal(root, run_id="other")
    assert any("digest the sender stated" in finding for finding in _verify(root, package.digest))


def test_demonstration_package_expires(ref1: World, tmp_path: Path) -> None:
    terms = DemonstrationTerms("2026-02-01T00:00:00+00:00")
    built = build_package(SCOPE, ref1.package_request(demonstration=terms), approvals=Approvals())
    root = _written(built, tmp_path)
    for moment, expired in (("2026-01-20T00:00:00+00:00", False), ("2026-02-02T00:00:00+00:00", True)):
        findings = verify_package(
            root, tenant_id=SCOPE.tenant_id, bundle_digest=built.digest, now=datetime.fromisoformat(moment)
        )
        assert bool(findings) is expired


@pytest.mark.parametrize(
    "content",
    [
        b"password = hunter22",
        b"session: " + b".".join([b"eyJ" + b"hbGciOiJIUzI1", b"eyJ" + b"zdWIiOiIxMjM0", b"c2lnbmF0dXJlLXBhcnQ"]),
        b"AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMIbPxRfiCY",
        b"export DB_PASSWORD=changeme",
        b'SIGNING_KEY = "a1b2c3d4e5f6"',
        b"config%3A%20sk%2D" + b"a1B2c3D4" * 6,
        b"INTERGRAX_LAKERA_API_KEY=a1b2c3d4e5",
        b"# INTERGRAX_LAKERA_API_KEY= a1b2c3d4e5",
        b"-----BEGIN PRIVATE KEY-----",
        b"C:\\Users\\someone\\data.csv",
        b"/home/someone/data.csv",
        b"https://api.customer-prod.com/v1",
        b"postgres://user:pw@db.invalid/x",
        b"http://localhost,user:pw@db.invalid/x",
        b'{"password": ["hunter22"]}',
        b'{"password": [\n  "hunter22"\n]}',
        b'DB_PASSWORD = ["a1b2c3d4e5f6"]',
        b'{"password": ["", "hunter22"]}',
        b"<password>changeme</password>",
        b"<password>\n  changeme\n</password>",
        b"<password><![CDATA[changeme]]></password>",
        b'<entry key="password">hunter22</entry>',
        b"http://localhost\n@db.invalid/x",
        b"url = 'http://localhost\\n@db.invalid/x'",
        b"http://localhost\\@db.invalid/x",
        b"http://example.com\\@db.invalid/x",
        b"postgres://user:p/w@db.invalid/x",
        b"postgres://user:$p/w1@db.invalid/x",
        b"postgres://user:{p/w1@db.invalid/x",
        b"postgres://user:99999/3x@db.invalid/x",
        b'password:\n  - "hunter22"\n',
        b"password:\n- hunter22\n",
        b"password: # of the test base\n  hunter22\n",
        b"password: # " + b"set by the owner of the test base " * 8 + b"\n  hunter22\n",
        b"password:\n  - - hunter22\n",
        b"postgres://user:support/x1@db.invalid/x",
        b"postgres://user:Passport/x1@db.invalid/x",
    ],
)
def test_secret_path_or_url_is_never_packaged(ref1: World, content: bytes) -> None:
    request = ref1.package_request(sources=(PackageSource("leak.txt", content, "SYNTHETIC"),))
    with pytest.raises(PackageExportRefused, match="sfx.reporting.leak"):
        build_package(SCOPE, request, approvals=Approvals())


def test_a_string_that_never_ends_is_read_once() -> None:
    """Decoding stays linear in the length, and a literal cut off by the end of the text is decoded all the same."""

    def seconds(length: int) -> float:
        content = b'\\"' * (length // 2)
        started = time.perf_counter()
        leak_findings(content)
        return time.perf_counter() - started

    assert leak_findings(b'{"note": "{\\"password\\": \\"hunter22')
    small = min(seconds(16 * 1024) for _ in range(3))
    # Six times the text: a quadratic search would take thirty-six times as long.
    assert seconds(96 * 1024) < 20 * max(small, 0.01)


def test_a_string_with_an_unknown_escape_is_read_all_the_same() -> None:
    assert leak_findings(rb'{"note": "\q {\"password\": \"changeme\"}"}')
    assert leak_findings(rb'{"note": "\q {\"password\": \"changeme')
    assert leak_findings(rb'{"note": "\q\npassword: changeme"}')
    assert leak_findings(rb'{"note": "\q p\u0061ssword=hunter2x"}')
    assert leak_findings(rb'{"note": "p\u0061ssword=hunter2x \u00')


def test_an_address_and_a_form_without_a_value_are_packaged(ref1: World) -> None:
    content = (
        b"Open http://localhost:8080/a@b or http://localhost:8080, then write to reader@example.test.\n"
        b"https://shop.example.test\nreader@example.test\n"
        b"https://shop.example.test:{port}/a@b https://localhost:port/a@b http://localhost:${PORT}/a@b\n"
        b"http://localhost:%d/a@b http://localhost:$HTTP_PORT/a@b http://localhost:serverPort/a@b\n"
        b'<label for="password">Password</label><password></password>\n{"password": "", "email": "a"}\n'
    )
    request = ref1.package_request(sources=(PackageSource("notes.txt", content, "SYNTHETIC"),))

    assert dict(build_package(SCOPE, request, approvals=Approvals()).files)["fixtures/notes.txt"] == content


def test_a_template_that_names_a_variable_without_a_value_is_packaged(ref1: World) -> None:
    """The scaffold ships ``.env.example``; an unset variable is a name, not a secret."""
    content = b"# INTERGRAX_LAKERA_API_KEY=\r\nSERVICE_API_KEY=\nAWS_SECRET_ACCESS_KEY=\nMAX_TOKENS=1000\n"
    request = ref1.package_request(sources=(PackageSource("env.example", content, "SYNTHETIC"),))

    assert dict(build_package(SCOPE, request, approvals=Approvals()).files)["fixtures/env.example"] == content


def test_sealed_content_is_refused(ref1: World) -> None:
    content = b"synthetic stand-in for a sealed file"
    base = ref1.package_request()
    for request in (
        replace(base, scenario_origin="SEALED"),
        replace(base, sources=(PackageSource("s.txt", content, "SEALED"),)),
        replace(
            base, sources=(PackageSource("s.txt", content, "SYNTHETIC"),), sealed_digests=frozenset({sha256(content)})
        ),
    ):
        with pytest.raises(PackageExportRefused, match="sfx.reporting.sealed_content"):
            build_package(SCOPE, request, approvals=Approvals())


def test_invalid_approval_is_refused(ref1: World) -> None:
    approvals = Approvals()
    approvals.refuse = True
    with pytest.raises(PackageExportRefused, match="sfx.reporting.approval"):
        build_package(SCOPE, ref1.package_request(), approvals=approvals)


def test_changed_tree_is_refused(ref1: World) -> None:
    request = ref1.package_request()
    (ref1.package_root / "added.py").write_bytes(b"x = 1\n")
    with pytest.raises(PackageExportRefused, match="sfx.reporting.package_tree"):
        build_package(SCOPE, request, approvals=Approvals())


def test_unsafe_source_name_is_refused(ref1: World) -> None:
    request = ref1.package_request(sources=(PackageSource("../x", b"{}", "SYNTHETIC"),))
    with pytest.raises(PackageExportRefused, match="sfx.reporting.source_name"):
        build_package(SCOPE, request, approvals=Approvals())


def test_a_package_with_a_withheld_value_is_not_built(ref1: World) -> None:
    request = ref1.package_request(sources=(PackageSource("notes.txt", b"note on Zofia Testowa", "SYNTHETIC"),))

    with masking(Masker(withheld={"REPORT": ("Zofia Testowa",)})), pytest.raises(PackageExportRefused) as refused:
        build_package(SCOPE, request, approvals=Approvals())

    assert refused.value.code == "sfx.reporting.personal_data"
    assert "Zofia" not in str(refused.value)
