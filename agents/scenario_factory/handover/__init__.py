# © Artur Czarnecki. All rights reserved.

"""Hand-over of a versioned result along a confirmed link (SFP-S16-04)."""

from __future__ import annotations

from .contracts import ResultReceipt, ScenarioResult
from .errors import HandoverRefused
from .publish import Dependent, ResultPublisher
from .receive import Delivery, ResultReceiver

__all__ = [
    "Delivery",
    "Dependent",
    "HandoverRefused",
    "ResultPublisher",
    "ResultReceipt",
    "ResultReceiver",
    "ScenarioResult",
]
