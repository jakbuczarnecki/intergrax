# © Artur Czarnecki. All rights reserved.

"""Host route for the signed business outcome webhook (W-ADAPT-7.2)."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from pydantic import ValidationError

from intergrax.applications._shared.adaptive_feature_flag_gate import resolve_effective_adaptive_profile
from intergrax.applications._shared.business_outcome_webhook_verifier import BusinessOutcomeWebhookVerifier
from intergrax.applications.contracts.business_outcome_webhook import BusinessOutcomeWebhookPayload
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.runtime.adaptive.signal_store import (
    BusinessOutcomeConflictError,
    SQLiteSignalStore,
    default_signal_store_path,
)

BUSINESS_OUTCOME_WEBHOOK_PATH = "/v1/adaptive/business-outcome"


def mount_business_outcome_webhook(app: FastAPI, env: ApplicationEnvironmentProfile) -> bool:
    """Mount the webhook when the adaptive profile enables it; return whether it was mounted.

    The HMAC signature is the only credential, so the route refuses every call without a signing secret.
    """
    adaptive = env.adaptive_profile
    config = adaptive.business_outcome_webhook
    if not adaptive.enabled or config is None or not config.enabled:
        return False
    store = SQLiteSignalStore(db_path=adaptive.signal_store_path or default_signal_store_path())

    async def receive_business_outcome(request: Request) -> dict[str, object]:
        verifier = BusinessOutcomeWebhookVerifier(config=config)
        if not verifier.enabled:
            raise HTTPException(status_code=503, detail="business outcome webhook signing secret not configured")
        body = await request.body()
        try:
            verifier.verify(headers=request.headers, body=body)
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        try:
            payload = BusinessOutcomeWebhookPayload.model_validate_json(body)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail="invalid business outcome payload") from exc
        effective = resolve_effective_adaptive_profile(
            adaptive,
            integration_profile=env.integration_profile,
            tenant_id=payload.tenant_id,
        )
        if not effective.enabled:
            raise HTTPException(status_code=404, detail="adaptive harness disabled for tenant")
        try:
            updated = store.attach_business_outcome(
                tenant_id=payload.tenant_id,
                run_id=payload.run_id,
                business_outcome=payload.business_outcome,
                weights=effective.utility_weights,
            )
        except BusinessOutcomeConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not updated:
            raise HTTPException(status_code=404, detail="no outcome signal for this tenant and run")
        return {"run_id": payload.run_id, "signals_updated": len(updated)}

    app.add_api_route(BUSINESS_OUTCOME_WEBHOOK_PATH, receive_business_outcome, methods=["POST"])
    return True
