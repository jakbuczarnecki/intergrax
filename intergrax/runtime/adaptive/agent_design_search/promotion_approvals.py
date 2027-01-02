# © Artur Czarnecki. All rights reserved.

"""Reference to a Governance stage approval as recorded by ADAS (AHS-W6-01).

ADAS stores no approval. Governance owns the durable record; ADAS keeps the opaque reference and
the scope it was granted for, so a running canary can ask Governance whether it is still live.
"""

from __future__ import annotations

import hashlib

from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import PromotionOperation
from intergrax.runtime.governance.contracts.stage_approval import (
    StageApprovalScope,
    StageApprovalStage,
)


def approval_reference_id(reference: str) -> str:
    """Identity of an approval that is safe to record and log; it is not the reference."""
    return hashlib.sha256(reference.encode("utf-8")).hexdigest()


def recorded_approval_scope(operation: PromotionOperation) -> StageApprovalScope | None:
    """The scope the recorded approval must still cover; ``None`` when the record names none."""
    if not operation.approval_reference or not operation.approval_artifact_id:
        return None
    request = operation.request
    return StageApprovalScope(
        tenant_id=request.tenant_id,
        workspace_id=request.workspace_id,
        artifact_id=operation.approval_artifact_id,
        version_id=request.target_version_id,
        stage=StageApprovalStage(request.stage.value),
    )
