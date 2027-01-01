# © Artur Czarnecki. All rights reserved.

"""Masking before a model call, a log line and a report (SFP-S7-04).

A masker withholds every value of every field that is not classified as not personal, and every
text that has the shape of a personal value. Only a processing record lifts this for a field.
Without a bound masker the shapes are still masked. Values of one character are not searched for.
"""

from __future__ import annotations

import contextvars
import logging
import re
import traceback
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Final

from .classification import FieldClassificationRecord
from .dataset import DataSet
from .errors import IntakeRefusalCode, IntakeRefused
from .patterns import PERSONAL_PATTERNS
from .processing_contracts import FieldPermission, MaskedUse

MASK: Final = "[MASKED]"
_USES: Final[tuple[MaskedUse, ...]] = ("MODEL_CALL", "LOG", "REPORT")
_MIN_VALUE: Final = 2


@dataclass(frozen=True, slots=True)
class Masker:
    #: Values to withhold and values a processing record permits, by use.
    withheld: dict[MaskedUse, tuple[str, ...]] = field(default_factory=dict, repr=False)
    permitted: dict[MaskedUse, frozenset[str]] = field(default_factory=dict, repr=False)

    @classmethod
    def from_data(
        cls,
        data: DataSet,
        classification: FieldClassificationRecord,
        permissions: Sequence[FieldPermission] = (),
    ) -> Masker:
        """Of the data set the classification was made for; another one is refused."""
        if classification.dataset_digest != data.digest:
            raise IntakeRefused(
                IntakeRefusalCode.CLASSIFICATION,
                "the field classification belongs to another data set; classify this one",
            )
        withheld: dict[MaskedUse, tuple[str, ...]] = {}
        permitted: dict[MaskedUse, frozenset[str]] = {}
        for use in _USES:
            allowed = {(item.table, item.column) for item in permissions if use in item.uses}
            hidden: set[str] = set()
            shown: set[str] = set()
            for table in data.tables:
                for index, column in enumerate(table.columns):
                    if not classification.is_personal(table.name, column.name):
                        continue
                    values = {record.values[index].text.strip() for record in table.records}
                    (shown if (table.name, column.name) in allowed else hidden).update(values)
            # A value that also stands in a withheld field stays withheld.
            longest = sorted((item for item in hidden if len(item) >= _MIN_VALUE), key=len, reverse=True)
            withheld[use] = tuple(longest)
            permitted[use] = frozenset(item.casefold() for item in shown - hidden)
        return cls(withheld, permitted)

    def mask(self, text: str, use: MaskedUse) -> str:
        folded = text.casefold()
        for value in self.withheld.get(use, ()):
            if value.casefold() in folded:
                text = re.sub(rf"(?<!\w){re.escape(value)}(?!\w)", MASK, text, flags=re.IGNORECASE)
        allowed = self.permitted.get(use, frozenset())
        for pattern in PERSONAL_PATTERNS:
            text = pattern.sub(lambda found: found[0] if found[0].casefold() in allowed else MASK, text)
        return text


_BOUND: contextvars.ContextVar[Masker | None] = contextvars.ContextVar("sfx_masker", default=None)
_SHAPES_ONLY: Final = Masker()


def bound_masker() -> Masker | None:
    return _BOUND.get()


def active_masker() -> Masker:
    return _BOUND.get() or _SHAPES_ONLY


@contextmanager
def masking(masker: Masker) -> Iterator[Masker]:
    """Bind the masker of the data being worked on, for this task and the calls below it."""
    token = _BOUND.set(masker)
    try:
        yield masker
    finally:
        _BOUND.reset(token)


class _MaskingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        masker = active_masker()
        message = record.getMessage()
        masked = masker.mask(message, "LOG")
        if masked != message:
            record.msg, record.args = masked, ()
        if record.exc_info:
            trace = "".join(traceback.format_exception(*record.exc_info))
            hidden = masker.mask(trace, "LOG")
            if hidden != trace:
                record.exc_info, record.exc_text = None, hidden
        return True


_FILTER: Final = _MaskingFilter()


def masked_logger(name: str) -> logging.Logger:
    """The only way a factory module gets its logger."""
    logger = logging.getLogger(name)
    logger.addFilter(_FILTER)
    return logger
