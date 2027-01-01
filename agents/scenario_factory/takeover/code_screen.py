# © Artur Czarnecki. All rights reserved.

"""Refusal of source code as a description (HP-8): judged by the content, never only by the name.

A heuristic on lines: one unmistakable construct refuses the document, and so do several weaker
code lines. It does not recognise pseudo-code or deliberately disguised code; a person who takes a
description over stays responsible for what is handed in. Every pattern is anchored and has no
nested ambiguous repetition, so a long line costs linear time.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Final

from .errors import TakeoverRefusalCode, TakeoverRefused

TEXT_SUFFIXES: Final = frozenset({"", ".md", ".markdown", ".txt", ".rst"})
CODE_SUFFIXES: Final = frozenset(
    ".py .pyi .pyc .ipynb .js .jsx .mjs .cjs .ts .tsx .java .kt .scala .go .rs .c .h .cpp .hpp .cs .rb .php "
    ".swift .sql .sh .bash .ps1 .bat .cmd .lua .r .m .vue .svelte".split()
)
_CODE_FENCES: Final = frozenset(
    "python py python3 javascript js jsx typescript ts tsx java kotlin scala go rust c cpp c++ csharp cs ruby php "
    "swift sql".split()
)
#: This many weak lines refuse a document.
WEAK_LIMIT: Final = 3

_NUMBERING: Final = re.compile(r"\d{1,4}[.):]\s+")
_FENCE: Final = re.compile(r"(?:`{3,}|~{3,})\s*([A-Za-z0-9+#-]*)")
_STRONG: Final = tuple(
    re.compile(pattern)
    for pattern in (
        r"#!/",
        r"(?:async\s+)?def\s+\w+\s*\(",
        r"class\s+\w+\s*[(:{]",
        r"from\s+[\w.]+\s+import\s+(?:\(|\*|\w+(?:\s+as\s+\w+)?(?:\s*,\s*\w+(?:\s+as\s+\w+)?)*,?\s*$)",
        r"import\s+\w+(?:\.\w+)+(?:\s+as\s+\w+)?\s*;?\s*$",
        r"import\s+[\w{}*, ]+\s+from\s+['\"]",
        r"(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*\w*\s*\(",
        r"(?:public|private|protected)\s+(?:static\s+)?(?:final\s+)?(?:class|interface|void|int|String)\b",
        r"(?:func|fn)\s+(?:\([^)]*\)\s*)?\w+\s*\(",
        r"(?:SELECT\s.+\sFROM\s|INSERT\s+INTO\s|CREATE\s+(?:TABLE|VIEW|INDEX)\s|UPDATE\s+\w+\s+SET\s)",
    )
)
_WEAK: Final = tuple(
    re.compile(pattern)
    for pattern in (
        r"import\s+\w+(?:\s+as\s+\w+)?\s*$",
        r"@\w+(?:\.\w+)*(?:\(|\s*$)",
        r"(?:const|let|var)\s+\w+\s*(?::\s*\w+\s*)?=\s*\S",
        r"(?:if|elif|for|while|with|except)\s.*(?:\(|==|!=|<=|>=|\sin\s|\sas\s).*:\s*$",
        r"(?:else|try|finally)\s*:\s*$",
        r"return(?:\s+\S+)?\s*;?\s*$",
        r"raise\s+\w*(?:Error|Exception)\b",
        r"[\w.\[\]]+\s*[-+*/]?=\s*[\w.]+\(.*\)\s*;?\s*$",
        r"[\w.]+\(.*\)\s*;\s*$",
        r".*(?:\)\s*\{|=>\s*\{)\s*$",
    )
)


def _bare(line: str) -> str:
    """The line without the markdown marks that quote or indent pasted text."""
    text = line.lstrip(" \t>*+-|`")
    numbered = _NUMBERING.match(text)
    return text[numbered.end() :].lstrip(" \t`") if numbered else text


def require_text_origin(origin: str) -> None:
    suffix = PurePosixPath(origin.replace("\\", "/")).suffix.lower()
    if suffix in CODE_SUFFIXES:
        raise TakeoverRefused(
            TakeoverRefusalCode.SOURCE_CODE,
            f"{origin}: a source code file is never an input; hand in the description of the scenario",
        )
    if suffix not in TEXT_SUFFIXES:
        raise TakeoverRefused(
            TakeoverRefusalCode.UNSUPPORTED_FORMAT,
            f"{origin}: only markdown or plain text is taken over; convert the document to one of them",
        )


def require_no_source_code(text: str, *, origin: str) -> None:
    """Raise when the text is or contains source code."""
    weak: list[int] = []
    for number, line in enumerate(text.splitlines(), 1):
        fence = _FENCE.match(line.lstrip(" \t>"))
        bare = _bare(line)
        if (fence is not None and fence.group(1).lower() in _CODE_FENCES) or any(p.match(bare) for p in _STRONG):
            _refuse(origin, number)
        if any(p.match(bare) for p in _WEAK):
            weak.append(number)
            if len(weak) >= WEAK_LIMIT:
                _refuse(origin, weak[0])


def _refuse(origin: str, line: int) -> None:
    raise TakeoverRefused(
        TakeoverRefusalCode.SOURCE_CODE,
        f"{origin}: line {line} is source code; remove the code and hand in the description only",
    )
