# © Artur Czarnecki. All rights reserved.

"""Turn an AHE-W7 dossier into the consumer reference of AHE-W8-02.

The dossier carries no tenant, so the tenant comes from the protocol whose digest the dossier pins.
"""

from __future__ import annotations

from intergrax.runtime.adaptive.agent_design_search.consumer_contracts import (
    ConsumerContractError,
    ConsumerEvidenceClass,
    W7EvidenceReference,
)

from scripts.qualification.ahe_w7.dossier import Dossier
from scripts.qualification.ahe_w7.protocol import Protocol


def w7_reference(dossier: Dossier, protocol: Protocol) -> W7EvidenceReference:
    if dossier.protocol_digest != protocol.digest:
        raise ConsumerContractError("the dossier was not produced under this protocol")
    return W7EvidenceReference(
        tenant_id=protocol.tenant_id,
        protocol_digest=dossier.protocol_digest,
        evidence_digest=dossier.evidence_digest,
        evidence_class=ConsumerEvidenceClass(dossier.evidence_class.value),
        protocol_approved=dossier.protocol_approved,
    )
