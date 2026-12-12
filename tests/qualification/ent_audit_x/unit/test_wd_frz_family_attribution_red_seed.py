# © Artur Czarnecki. All rights reserved.

"""AFS-W3G-08: one red seed per mapped stage-gate check (ENT-A-AUD/CTL/DEBT/FRZ/HRN/TRC-01).

The six checks assert FRZ family attribution only. A seed that renames the check out of its family must turn
the attribution assertion red and must show up as a default-fallthrough check.
"""

from __future__ import annotations

import dataclasses

import pytest
from intergrax.platform.enterprise_audit import digests
from intergrax.platform.enterprise_audit.digests import _frz_for_check
from intergrax.platform.enterprise_audit.manifest import load_default_manifest

_MANIFEST = load_default_manifest()
_SEEDED_ID = "ENT-A-ZZZ-01"


@pytest.mark.parametrize("family", ["AUD", "CTL", "DEBT", "FRZ", "HRN", "TRC"])
def test_wd_stage_gate_check_red_seed_unmapped_rename_is_detected(family: str) -> None:
    check_id = f"ENT-A-{family}-01"
    index = next(i for i, c in enumerate(_MANIFEST) if c.check_id == check_id)
    assert _frz_for_check(_MANIFEST[index]) == (f"FRZ-{family}-*",)

    seeded = dataclasses.replace(_MANIFEST[index], check_id=_SEEDED_ID)
    assert _frz_for_check(seeded) != (f"FRZ-{family}-*",)

    manifest = (*_MANIFEST[:index], seeded, *_MANIFEST[index + 1 :])
    assert _SEEDED_ID in digests.frz_default_fallback_check_ids(manifest)
