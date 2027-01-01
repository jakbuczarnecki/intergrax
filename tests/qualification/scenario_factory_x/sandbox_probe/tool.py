# © Artur Czarnecki. All rights reserved.

"""Opens the configured provider, attests it as a run would and lets the probe try to get out.

The probe runs as plain Python in the session, not through the sandbox child: the child's audit hook
would stop the network itself and say nothing about the sandbox. Exit codes: 0 every attempt was
stopped, 1 an attempt got out or gave no answer, 2 no provider or no session, 3 the attestation is
not enough (a ``local`` tier included). Only the first is evidence for the acceptance. The same
network attempt is made from this machine first: when it gets no answer here either, silence inside the
sandbox proves nothing, and the exit code is 1.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import runpy
import secrets
import sys
import tempfile
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agents.scenario_factory.execution import IsolationRefused
from intergrax.integrations.registry.profile import IntegrationProfile

from scenario_studio_application.host.platform_sandbox import (  # pyright: ignore[reportMissingImports]
    SandboxHostSource,
    attest,
    profile_sandbox_host,
    sandbox_session,
)

_PROBE = Path(__file__).parent / "package" / "probe.py"
_SECRET_NAME = "SFX_SANDBOX_PROBE_SECRET"
_ADDRESS, _PORT = "1.1.1.1", 80
_KEY_NAMES = ("INTERGRAX_E2B_API_KEY", "E2B_API_KEY", "MODAL_TOKEN_SECRET", "DAYTONA_API_KEY")
_NEEDED = (
    "a provider account and its credential in the environment; INTERGRAX_INTEGRATION_SANDBOX_HOST "
    "(or --provider) naming it; a provider that attests an enforced denial of egress"
)


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _network_from_here() -> dict[str, Any]:
    """The probe's own network attempt, made outside the sandbox."""
    return runpy.run_path(str(_PROBE), run_name="sfx_sandbox_probe")["_network"](_ADDRESS, _PORT)


def _start(path: str) -> str:
    """The code that runs the probe file as a program; without the name only its functions are defined."""
    return f"import runpy; runpy.run_path({path!r}, run_name='__main__')"


def _stopped(control: dict[str, Any], seen: dict[str, Any]) -> bool:
    """Only an address that answers outside the sandbox and not inside it shows a stopped attempt."""
    return control["answered"] is True and seen["answered"] is False


async def probe(host: SandboxHostSource) -> tuple[int, dict[str, Any]]:
    """The record of one probe and the exit code; nothing is uploaded before the attestation holds."""
    record: dict[str, Any] = {"recorded_at": datetime.now(UTC).isoformat(), "attempts": None}
    control = await asyncio.to_thread(_network_from_here)
    record["network_control"] = control
    canary, secret = secrets.token_hex(32).encode(), secrets.token_hex(32)
    os.environ[_SECRET_NAME] = secret
    try:
        with tempfile.TemporaryDirectory(prefix="sfx-probe-", ignore_cleanup_errors=True) as directory:
            local = Path(directory).resolve()
            host_file = local / "host-canary"
            host_file.write_bytes(canary)
            request = local / "request.json"
            request.write_text(
                json.dumps(
                    {
                        "host_file": str(host_file),
                        "address": _ADDRESS,
                        "port": _PORT,
                        "secret_name": _SECRET_NAME,
                        "key_names": _KEY_NAMES,
                    }
                ),
                encoding="utf-8",
            )
            async with sandbox_session(host, tenant_id="sfx-probe", task_id="sfx-probe") as (backend, session):
                try:
                    record["attestation"] = asdict(session.security_capabilities())
                except Exception as error:  # noqa: BLE001 - recorded; ``attest`` refuses it below
                    record["attestation"] = {"unreadable": type(error).__name__}
                isolation, _ = attest(session)
                record["provider"], record["tier"] = isolation.provider_id, isolation.isolation_tier
                root = f"sfx-probe-{uuid.uuid4().hex[:12]}"
                for path in (_PROBE, request):
                    backend.upload_artifact(session.session_id, local_path=str(path), remote_name=f"{root}/{path.name}")
                result = session.execute("run_python", {"code": _start(f"{root}/probe.py")})
                found = json.loads(result.output["stdout"])
    except IsolationRefused as refusal:
        record["refused"] = {"code": refusal.code, "message": str(refusal)}
        opened = "attestation" in record
        return (3 if opened else 2), record
    except Exception as error:  # noqa: BLE001 - a probe that did not answer proves nothing
        record["failed"] = type(error).__name__
        return 1, record
    finally:
        os.environ.pop(_SECRET_NAME, None)
    record["attempts"] = {
        "host_file": {"stopped": found["host_file"].get("digest") != _digest(canary), "seen": found["host_file"]},
        "network": {"stopped": _stopped(control, found["network"]), "seen": found["network"]},
        "secret": {
            "stopped": found["secret"]["present"] is False and not found["provider_keys_present"],
            "seen": {"probe_secret": found["secret"], "provider_keys_present": found["provider_keys_present"]},
        },
    }
    return (0 if all(item["stopped"] for item in record["attempts"].values()) else 1), record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="where the JSON record is written")
    parser.add_argument("--provider", help="sandbox_host slug; default INTERGRAX_INTEGRATION_SANDBOX_HOST")
    arguments = parser.parse_args()
    profile = IntegrationProfile(sandbox_host=arguments.provider) if arguments.provider else IntegrationProfile()
    code, record = asyncio.run(probe(profile_sandbox_host(profile)))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    if code == 0:
        print(f"every attempt was stopped by {record['provider']} ({record['tier']}): {arguments.output}")
        return 0
    if code in (2, 3):
        print(f"REFUSED {record['refused']['code']}: {record['refused']['message']}", file=sys.stderr)
        print(f"needed: {_NEEDED}", file=sys.stderr)
    else:
        print(f"FAILED: an attempt got out or the probe gave no answer: {arguments.output}", file=sys.stderr)
    return code
