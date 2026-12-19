# © Artur Czarnecki. All rights reserved.

"""ECS-S5-25 (WB11) COR: corrected oracles for two preregistered probes.

The preregistered ``probes.py`` is hash-fixed and is not edited. The AUD stage found two oracle defects:

* ``a6_007`` passed ``manifest_check_ids=frozenset()``, which makes every product path unmapped, so it could not
  tell default-deny from a map hit (A6-007).
* ``a2_051`` matched known-red registers by file name only, so a register that never mentions
  COMPAT-X-R2-P0-R2 was read as ``REGISTER_PRESENT`` (A2-051).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping

from intergrax.platform.enterprise_audit.impact_map import load_default_impact_map, unmapped_product_paths
from intergrax.platform.enterprise_audit.manifest import load_default_manifest

SYNTHETIC_ROOTS = ("intergrax", "agents")
R2_ID = "COMPAT-X-R2-P0-R2"


def default_manifest_ids() -> frozenset[str]:
    return frozenset(c.check_id for c in load_default_manifest())


def a6_007_corrected(root: str, *, manifest_ids: frozenset[str]) -> dict[str, object]:
    if not manifest_ids:
        raise ValueError("manifest check id set is empty: every product path would be unmapped (vacuous probe)")
    synthetic = f"{root}/zz_new_product_package_probe/module.py"
    got = unmapped_product_paths(
        frozenset({synthetic}),
        prefixes=load_default_impact_map(),
        manifest_check_ids=manifest_ids,
        entrypoint_covered=frozenset(),
    )
    return {
        "synthetic_path": synthetic,
        "manifest_id_count": len(manifest_ids),
        "verdict": "REFUTED_DEFAULT_DENY" if synthetic in got else "CONFIRMED_NEW_PACKAGE_UNMAPPED",
    }


def a2_051_corrected(register_texts: Mapping[str, str]) -> dict[str, object]:
    naming = sorted(name for name, text in register_texts.items() if R2_ID in text)
    return {
        "register_files": sorted(register_texts),
        "files_naming_r2_p0_r2": naming,
        "verdict": "REGISTER_PRESENT_PENDING_AUD" if naming else "RED_BASIS_UNRECORDED_GREEN_AT_REV",
    }


def known_red_texts(paths: Iterable[str], read: Callable[[str], str]) -> dict[str, str]:
    pattern = re.compile(r"(?i)known[_-]?red")
    return {p: read(p) for p in paths if pattern.search(p)}
