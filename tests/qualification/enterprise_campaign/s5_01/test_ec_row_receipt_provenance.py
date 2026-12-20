# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import importlib.util
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
_CLASSIFY = _REPO / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-01/classify_evidence_reuse.py"


def _load_classify():
    spec = importlib.util.spec_from_file_location("classify_evidence_reuse", _CLASSIFY)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_enrich_ec_row_provenance_appends_receipt_shas() -> None:
    mod = _load_classify()
    pin = "c9ebf113fd0a66d04e4d43b5d59e584178a18132"
    items = [
        {"id": "EC-09", "kind": "EC_ROW", "text": "Partial. 186 findings accounted.", "ec_rows": ["EC-09"]},
        {
            "id": "RECEIPT:ec09.md",
            "kind": "RECEIPT",
            "ec_rows": ["EC-09"],
            "paths": ["docs/example.md"],
        },
    ]
    receipt_texts = {"RECEIPT:ec09.md": f"Independent verification recorded at `{pin}`."}
    mod.enrich_ec_row_provenance(items, receipt_texts)
    assert pin in items[0]["text"]
