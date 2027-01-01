# © Artur Czarnecki. All rights reserved.

"""Shapes of personal values in text. Every quantifier is bounded, so long input stays linear.

Names, addresses and other free text have no shape and are not found here.
"""

from __future__ import annotations

import re

PERSONAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    # e-mail address
    re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,8}"),
    # IBAN, compact or in groups of four
    re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}[0-9]{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?(?![A-Za-z0-9])"),
    # phone number with a country code
    re.compile(r"(?<![\w+])\+[0-9]{1,3}(?:[ -]?[0-9]{2,4}){2,4}(?![0-9])"),
    # phone number written 000 000 000 or 000-000-000
    re.compile(r"(?<![0-9-])[0-9]{3}[ -][0-9]{3}[ -][0-9]{3}(?![0-9-])"),
    # 11-digit national identifier
    re.compile(r"(?<![0-9A-Za-z])[0-9]{11}(?![0-9A-Za-z])"),
)


def holds_personal_pattern(text: str) -> bool:
    return any(pattern.search(text) for pattern in PERSONAL_PATTERNS)
