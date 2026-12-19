# © Artur Czarnecki. All rights reserved.
"""Read-only provenance inventory of PIS ``create_work`` intents (NT-PRD-08-2).

A CREATE intent that neither a governed execution result nor a CREATE follow-on record
of the GCA store binds is PIS-only: its history is unproven (legacy CREATE compatibility
decision 01). Exit 1 lists those invocation ids, exit 2 means a store could not be read.
Exit 0 is not history compatibility evidence and admits nothing (decision 02).
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from intergrax.contracts.governed_execution_result import parse_governed_execution_result_json
from intergrax.contracts.governed_external_work_create_follow_on import (
    parse_governed_external_work_create_follow_on_record_json,
)
from intergrax.contracts.provider_invocation import ProviderInvocation


def _payloads(db_path: Path, query: str) -> list[str]:
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        return [row[0] for row in conn.execute(query)]


def pis_only_create_invocation_ids(*, pis_db: Path, gca_db: Path) -> tuple[str, ...]:
    """Return ``create_work`` invocation ids in the PIS that no GCA record binds."""
    intents = (
        ProviderInvocation.model_validate_json(payload)
        for payload in _payloads(pis_db, "SELECT payload FROM provider_invocation_intents")
    )
    creates = {item.invocation_id for item in intents if item.operation == "create_work"}
    bound = {
        parse_governed_execution_result_json(payload).provider_invocation.invocation_id
        for payload in _payloads(gca_db, "SELECT payload FROM gca_execution_results")
    }
    bound.update(
        parse_governed_external_work_create_follow_on_record_json(payload).create_provider_invocation_id
        for payload in _payloads(gca_db, "SELECT payload FROM gca_create_follow_on")
    )
    return tuple(sorted(creates - bound))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pis-db", type=Path, required=True)
    parser.add_argument("--gca-db", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        unresolved = pis_only_create_invocation_ids(pis_db=args.pis_db, gca_db=args.gca_db)
    except (sqlite3.Error, ValueError) as exc:
        print(f"history unreadable: {type(exc).__name__}", file=sys.stderr)
        return 2
    for invocation_id in unresolved:
        print(invocation_id)
    return 1 if unresolved else 0


if __name__ == "__main__":
    sys.exit(main())
