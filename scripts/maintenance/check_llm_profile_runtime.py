#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""AUDIT-IDEAL-6.7 — validate_runtime(LLMProfile) startup validation path."""

from __future__ import annotations

import sys


def main() -> int:
    from intergrax.llm_adapters.registry.profile import LLMProfile, validate_runtime

    profile = LLMProfile.lab()
    warnings = validate_runtime(profile)
    if not isinstance(warnings, list):
        print("validate_runtime must return list[str]", file=sys.stderr)
        return 1
    print(f"OK: validate_runtime(LLMProfile) ({len(warnings)} warning(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
