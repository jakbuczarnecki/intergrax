# © Artur Czarnecki. All rights reserved.

"""The domain model of the Reconciliation family (CON-P-02 entities): what every column means.

A field is one meaning. ``aliases`` are the column names by which the files of a case call it, so a
field used by both cases is visible as such: ``quantity`` is ``quantity`` in one and ``hours`` in the
other.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.specification.domain_model import DomainEntity, DomainField, FieldType

from .case import CASE_FILES, CaseKind
from .errors import refused

DOMAIN_MODEL_VERSION: Final = "1.0.0"

#: Which entity the records of each file are.
FILE_ENTITIES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "invoices.csv": "billed_line",
        "invoice_lines.csv": "billed_line",
        "orders.csv": "agreed_price",
        "contracts.csv": "agreed_price",
        "receipts.csv": "performance",
        "time_entries.csv": "performance",
    }
)


def _field(field_id: str, field_type: FieldType, meaning: str, *aliases: str) -> DomainField:
    return DomainField(
        field_id=field_id, field_type=field_type, meaning=meaning, required=False, aliases=aliases or (field_id,)
    )


def domain_entities() -> tuple[DomainEntity, ...]:
    return (
        DomainEntity(
            entity_id="billed_line",
            meaning="One line that charges for a delivery or for work, or credits such a line",
            fields=(
                _field("document_id", "IDENTIFIER", "Invoice or credit note", "invoice_id"),
                _field("line_no", "IDENTIFIER", "Line of the document"),
                _field("quantity", "QUANTITY", "Billed quantity or hours", "quantity", "hours"),
                _field("unit_price", "MONEY", "Billed price of one unit or hour", "unit_price", "hourly_rate"),
                _field("currency", "TEXT", "Currency of the price"),
                _field("document_type", "TEXT", "INVOICE or CREDIT_NOTE"),
                _field("corrects_document_id", "IDENTIFIER", "Document it corrects", "corrects_invoice_id"),
                _field("supplier_id", "IDENTIFIER", "Who bills"),
                _field("order_id", "IDENTIFIER", "Order it refers to"),
                _field("order_line_no", "IDENTIFIER", "Order line it refers to"),
                _field("item_id", "IDENTIFIER", "What was delivered"),
                _field("invoiced_on", "DATE", "Date of the invoice"),
                _field("project_id", "IDENTIFIER", "Project the work belongs to"),
                _field("role", "TEXT", "Role the work was done in"),
                _field("period_from", "DATE", "First day of the billed work"),
                _field("period_to", "DATE", "Last day of the billed work"),
            ),
        ),
        DomainEntity(
            entity_id="agreed_price",
            meaning="What was agreed to pay for one unit: an order line or a contract rate",
            fields=(
                _field("agreement_id", "IDENTIFIER", "Order or contract", "order_id", "contract_id"),
                _field("line_no", "IDENTIFIER", "Order line"),
                _field("unit_price", "MONEY", "Agreed price of one unit or hour", "unit_price", "hourly_rate"),
                _field("currency", "TEXT", "Currency of the price"),
                _field(
                    "quantity_limit", "QUANTITY", "Ordered quantity or monthly cap", "quantity", "monthly_hours_cap"
                ),
                _field("valid_from", "DATE", "Agreed on, or valid from", "ordered_on", "valid_from"),
                _field("valid_to", "DATE", "Valid until"),
                _field("supplier_id", "IDENTIFIER", "Who delivers"),
                _field("item_id", "IDENTIFIER", "What is ordered"),
                _field("project_id", "IDENTIFIER", "Project of the contract"),
                _field("role", "TEXT", "Role the rate is for"),
            ),
        ),
        DomainEntity(
            entity_id="performance",
            meaning="What was in fact received or worked",
            fields=(
                _field("record_id", "IDENTIFIER", "Receipt or time entry", "receipt_id", "entry_id"),
                _field("quantity", "QUANTITY", "Received quantity or worked hours", "quantity", "hours"),
                _field("performed_on", "DATE", "Day of receipt or work", "received_on", "worked_on"),
                _field("order_id", "IDENTIFIER", "Order received against"),
                _field("line_no", "IDENTIFIER", "Order line received against"),
                _field("project_id", "IDENTIFIER", "Project worked on"),
                _field("person_id", "IDENTIFIER", "Who worked"),
                _field("role", "TEXT", "Role worked in"),
                _field("billable", "BOOLEAN", "Whether the work may be billed"),
            ),
        ),
    )


def domain_model_digest() -> str:
    return canonical_digest([entity.model_dump(mode="json") for entity in domain_entities()])


def fields_of(kind: CaseKind) -> frozenset[str]:
    """``entity.field`` of every column the files of a case of this kind hold."""
    entities = {entity.entity_id: entity for entity in domain_entities()}
    used: set[str] = set()
    for name, shape in CASE_FILES[kind].items():
        entity = entities[FILE_ENTITIES[name]]
        for column in shape.columns:
            fields = [item.field_id for item in entity.fields if column in item.aliases]
            if len(fields) != 1:
                raise refused("model_column", f"{name}: column {column!r} is not one field of {entity.entity_id}")
            used.add(f"{entity.entity_id}.{fields[0]}")
    return frozenset(used)
