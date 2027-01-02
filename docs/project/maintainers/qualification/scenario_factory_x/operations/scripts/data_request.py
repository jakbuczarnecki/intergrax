# © Artur Czarnecki. All rights reserved.

"""Data requests of the runbook: list processings, hand out a held file, delete, verify, purge expired."""

from __future__ import annotations

import argparse
from pathlib import Path

from agents.scenario_factory.intake import (
    CustomerDataPlane,
    CustomerDataProcessingRecord,
    DataDeletionProof,
    IntakeRefused,
    ObjectStorageContentEraser,
    ProcessingRef,
    SourceIntakeService,
)
from agents.scenario_factory.intake.processing_contracts import DataHoldingRecord
from agents.scenario_factory.persistence.scope import DATA_HOLDING_KIND, PROCESSING_RECORD_KIND
from ops_common import Stores, clock, open_stores, parser, person, run
from ops_deployment import kind_ids


def plane(stores: Stores) -> CustomerDataPlane:
    # No scanner: these scripts take nothing in.
    return CustomerDataPlane(
        records=stores.records,
        intake=SourceIntakeService(content_store=stores.content, scanner=None),
        eraser=ObjectStorageContentEraser(stores.objects),
        clock=clock,
    )


def processings(stores: Stores) -> list[CustomerDataProcessingRecord]:
    records = (
        stores.records.current(stores.scope, artifact_id, CustomerDataProcessingRecord)
        for artifact_id in kind_ids(stores, PROCESSING_RECORD_KIND)
    )
    return [record for record in records if record is not None]


def find(stores: Stores, processing_id: str) -> ProcessingRef:
    for record in processings(stores):
        if record.processing_id == processing_id:
            return ProcessingRef(stores.scope, record.work_item_id, record.scenario_id, record.processing_id)
    raise SystemExit(f"no processing record {processing_id} in this tenant and workspace; run 'list'")


def holding(stores: Stores, ref: ProcessingRef) -> DataHoldingRecord | None:
    return stores.records.current(ref.scope, ref.artifact_id(DATA_HOLDING_KIND), DataHoldingRecord)


def show_proof(proof: DataDeletionProof) -> None:
    print(f"processing={proof.processing_id} trigger={proof.trigger} outcome={proof.outcome}")
    print(f"contents={len(proof.content_digests)} proof_version={proof.version}")
    for entry in proof.stores:
        if entry.status in ("ERASED_VERIFIED", "NOT_ERASED", "NOT_PROVEN"):
            print(f"  {entry.status:16} {entry.store_id} ({entry.owner}): {entry.detail}")
    for item in proof.missing_platform:
        print(f"  missing: {item}")


def listing(stores: Stores, arguments: argparse.Namespace) -> None:
    found = processings(stores)
    if not found:
        print("no processing record in this tenant and workspace")
    for record in found:
        ref = find(stores, record.processing_id)
        held = holding(stores, ref)
        state, label = "nothing held", "content"
        if held is not None:
            state = f"{held.state}, {len(held.content_digests)} content(s)"
        if held is not None and held.state == "DELETION_REQUESTED":
            try:
                plane(stores).verify_deletion(ref)
            except IntakeRefused as refusal:
                state = f"DELETION_REQUESTED, erasure NOT PROVEN ({refusal.code.value}); run delete"
            else:
                state = f"ERASED, 0 contents held ({len(held.content_digests)} erased, verified now)"
                label = "erased content"
        print(f"processing={record.processing_id} scenario={record.scenario_id} work_item={record.work_item_id}")
        print(f"  purpose={record.purpose!r} legal_basis={record.legal_basis!r} origin={record.data_origin}")
        print(f"  retention_until={record.retention_until} holding: {state}")
        for digest in () if held is None else held.content_digests:
            print(f"  {label} {digest}")
        for processor in record.sub_processors:
            print(f"  sub-processor {processor.name} ({processor.location}): {processor.purpose}")


def extract(stores: Stores, arguments: argparse.Namespace) -> None:
    body = plane(stores).content(find(stores, arguments.processing), arguments.digest)
    target: Path = arguments.into
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)
    print(f"WROTE {len(body)} bytes to {target}; deliver it over an agreed channel and delete your copy")


def delete(stores: Stores, arguments: argparse.Namespace) -> None:
    show_proof(plane(stores).delete(find(stores, arguments.processing), principal=person(arguments.person)))


def verify(stores: Stores, arguments: argparse.Namespace) -> None:
    proof = plane(stores).verify_deletion(find(stores, arguments.processing))
    print("VERIFIED")
    show_proof(proof)


def purge(stores: Stores, arguments: argparse.Namespace) -> None:
    proofs = plane(stores).purge_expired(stores.scope, arguments.work_item, principal=person(arguments.person))
    print(f"{len(proofs)} expired processing(s) deleted")
    for proof in proofs:
        show_proof(proof)


def main() -> None:
    top = parser(__doc__ or "")
    commands = top.add_subparsers(required=True)
    for name, action, options in (
        ("list", listing, ()),
        ("extract", extract, ("processing", "digest")),
        ("delete", delete, ("processing", "person")),
        ("verify", verify, ("processing",)),
        ("purge", purge, ("work-item", "person")),
    ):
        command = commands.add_parser(name)
        command.set_defaults(action=action)
        for option in options:
            command.add_argument(f"--{option}", required=True)
        if action is extract:
            command.add_argument("--into", required=True, type=Path)
    arguments = top.parse_args()
    with open_stores(arguments) as stores:
        arguments.action(stores, arguments)


if __name__ == "__main__":
    run(main)
