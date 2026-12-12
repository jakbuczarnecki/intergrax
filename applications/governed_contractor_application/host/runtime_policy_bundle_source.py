# © Artur Czarnecki. All rights reserved.

"""Product source of the immutable runtime policy bundle (file path, digest provenance).

The bundle is a declarative, attested-ready artifact distinct from the live runtime policy
(``intergrax.runtime.policy.policy_bundle.RuntimePolicyBundle``). It is read from an explicit
file path only; a missing file, an unreadable or invalid document, a missing or mismatched
canonical digest, or a mismatch with the pinned digest fails closed.
"""

from __future__ import annotations

import json
from pathlib import Path

from intergrax.contracts.runtime_policy_bundle import ImmutableRuntimePolicyBundle


def load_runtime_policy_bundle_from_path(
    path: Path,
    *,
    expected_digest: str | None = None,
) -> ImmutableRuntimePolicyBundle:
    """Load and verify an immutable policy bundle; raise ``ValueError`` on any defect."""
    resolved = Path(path)
    if not resolved.is_file():
        raise ValueError(f"runtime policy bundle file not found: {resolved}")
    try:
        document = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"runtime policy bundle file unreadable: {resolved}") from exc
    if not isinstance(document, dict):
        raise ValueError("runtime policy bundle document must be a JSON object")
    try:
        bundle = ImmutableRuntimePolicyBundle.model_validate(document)
    except ValueError as exc:
        raise ValueError(f"runtime policy bundle invalid: {exc}") from exc
    if not bundle.canonical_digest.strip():
        raise ValueError("runtime policy bundle requires a canonical_digest (digest provenance)")
    if bundle.canonical_digest != bundle.compute_digest():
        raise ValueError("runtime policy bundle canonical_digest does not match its content")
    pinned = (expected_digest or "").strip()
    if pinned and pinned != bundle.canonical_digest:
        raise ValueError("runtime policy bundle digest does not match the pinned digest")
    return bundle


__all__ = ["load_runtime_policy_bundle_from_path"]
