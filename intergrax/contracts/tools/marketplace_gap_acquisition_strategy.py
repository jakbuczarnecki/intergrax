"""Neutral identity of the marketplace gap acquisition strategy.

Single definition shared by the marketplace engine and the tools layer, so
that tools never import the marketplace engine for this constant.
"""

from __future__ import annotations

from typing import Final

MARKETPLACE_GAP_ACQUISITION_STRATEGY_ID: Final = "marketplace.gap_acquisition.v1"

__all__ = ["MARKETPLACE_GAP_ACQUISITION_STRATEGY_ID"]
