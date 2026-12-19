# © Artur Czarnecki. All rights reserved.

"""NT-TEN-10: tool input contracts require a non-blank tenant_id (missing, empty and blank are rejected)."""

from __future__ import annotations

import pytest
from intergrax.tools.providers.cloud_platform.contracts import CloudPlatformHealthInput, CloudPlatformResolveInput
from intergrax.tools.providers.notify.contracts import (
    NotifyCancelScheduledInput,
    NotifyDispatchDueInput,
    NotifyListScheduledInput,
    NotifyScheduleInput,
    NotifySendBatchInput,
    NotifySendInput,
)
from intergrax.tools.providers.vector_store.contracts import (
    VectorStoreCountInput,
    VectorStoreDeleteInput,
    VectorStoreHealthInput,
    VectorStoreListCollectionsInput,
)
from pydantic import ValidationError

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_MODELS = [
    CloudPlatformHealthInput,
    CloudPlatformResolveInput,
    NotifyCancelScheduledInput,
    NotifyDispatchDueInput,
    NotifyListScheduledInput,
    NotifyScheduleInput,
    NotifySendBatchInput,
    NotifySendInput,
    VectorStoreCountInput,
    VectorStoreDeleteInput,
    VectorStoreHealthInput,
    VectorStoreListCollectionsInput,
]


def _tenant_rejected(model: type, payload: dict[str, object]) -> bool:
    try:
        model.model_validate(payload)  # type: ignore[attr-defined]
    except ValidationError as exc:
        return any(err["loc"] == ("tenant_id",) for err in exc.errors())
    return False


@pytest.mark.parametrize("model", _MODELS, ids=lambda m: m.__name__)
@pytest.mark.parametrize("payload", [{}, {"tenant_id": ""}, {"tenant_id": "   "}], ids=["missing", "empty", "blank"])
def test_tool_input_rejects_missing_or_blank_tenant(model: type, payload: dict[str, object]) -> None:
    assert _tenant_rejected(model, payload)


@pytest.mark.parametrize("model", _MODELS, ids=lambda m: m.__name__)
def test_tool_input_accepts_a_real_tenant_at_the_tenant_field(model: type) -> None:
    assert not _tenant_rejected(model, {"tenant_id": "tenant-a"})
