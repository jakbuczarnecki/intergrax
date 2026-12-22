# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""HTTP answer for caller input that claims runtime-owned task state."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from intergrax.runtime.task.task_metadata_bridge import UntrustedTaskStateError

# Generic on purpose: the response never echoes caller-supplied values.
UNTRUSTED_TASK_STATE_DETAIL = "task metadata claims runtime-owned state"


def is_untrusted_task_state(exc: BaseException) -> bool:
    """True for the refusal itself and for a validation error caused only by it."""
    if isinstance(exc, UntrustedTaskStateError):
        return True
    if not isinstance(exc, ValidationError):
        return False
    errors = exc.errors()
    return bool(errors) and all(
        isinstance(error.get("ctx", {}).get("error"), UntrustedTaskStateError) for error in errors
    )


async def _refusal_handler(request: Request, exc: Exception) -> JSONResponse:
    if not is_untrusted_task_state(exc):
        raise exc  # an internal validation fault stays a server error
    return JSONResponse(status_code=422, content={"detail": UNTRUSTED_TASK_STATE_DETAIL})


def register_untrusted_task_state_handler(app: FastAPI) -> None:
    app.add_exception_handler(UntrustedTaskStateError, _refusal_handler)
    app.add_exception_handler(ValidationError, _refusal_handler)
