#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""T-AF2-RW-GATES: NOT_COMPOSED trust admission cannot pass through when enforcement is required."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from intergrax.applications._shared.deploy_activate_pipeline import (
    DeployActivatePipelineContext,
    RevisionTrustAdmissionNotComposedError,
    RevisionTrustAdmissionState,
    _resolve_revision_trust_admission,
    assert_composed_revision_trust_admission,
)


def _probe_not_composed_raises() -> None:
    """Exercise the NOT_COMPOSED resolution path with enforcement enabled (no live deploy)."""

    class _Composition:
        agent_capability_runtime = None

    ctx = DeployActivatePipelineContext(
        composition=_Composition(),  # type: ignore[arg-type]
        services=object(),  # type: ignore[arg-type]
        mutation_authorization_boundary=object(),  # type: ignore[arg-type]
        environment_tenant_resolver=object(),  # type: ignore[arg-type]
        require_composed_trust_admission=True,
    )
    _hook, state = _resolve_revision_trust_admission(ctx)
    assert state is RevisionTrustAdmissionState.NOT_COMPOSED
    assert_composed_revision_trust_admission(ctx, state)


def _closed_world(root: Path) -> int:
    """Static closed-world check of the NOT_COMPOSED capabilities (AFS-W2-03); fails closed."""
    from scripts.gates.not_composed_closed_world import check_closed_world
    from scripts.gates.not_composed_declarations import DECLARATIONS

    try:
        violations = check_closed_world(root, DECLARATIONS)
    except (OSError, ValueError) as exc:
        print(f"DENIED: closed-world check could not run ({type(exc).__name__}: {exc})", file=sys.stderr)
        return 1
    if violations:
        for violation in violations:
            print(f"DENIED: {violation.render()}", file=sys.stderr)
        return 1
    count = sum(len(v) for v in DECLARATIONS.values())
    print(f"OK: NOT_COMPOSED closed world holds ({len(DECLARATIONS)} capabilities, {count} declared entry symbols)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Run in-repo NOT_COMPOSED probe (raises on pass-through when enforcement is required)",
    )
    parser.add_argument(
        "--closed-world",
        action="store_true",
        help="Static check: declared entry symbols of NOT_COMPOSED capabilities have no production reference",
    )
    parser.add_argument("--root", default=".", help="Tree root for --closed-world (default: current directory)")
    args = parser.parse_args()
    if not args.probe and not args.closed_world:
        print("DENIED: specify --probe or --closed-world to exercise NOT_COMPOSED reachability", file=sys.stderr)
        return 1
    if args.closed_world:
        code = _closed_world(Path(args.root))
        if code != 0 or not args.probe:
            return code
    try:
        _probe_not_composed_raises()
    except RevisionTrustAdmissionNotComposedError as exc:
        print(f"OK: NOT_COMPOSED reachability refuses pass-through ({type(exc).__name__})")
        return 0
    except Exception as exc:
        print(
            f"DENIED: unexpected exception during NOT_COMPOSED probe ({type(exc).__name__}: {exc})",
            file=sys.stderr,
        )
        return 1
    print("DENIED: NOT_COMPOSED path passed through without raising", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
