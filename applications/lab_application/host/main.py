# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import os

from dotenv import load_dotenv
from intergrax.applications._shared.development_serving_guard import refuse_strict_development_serving
from intergrax.applications._shared.lab_environment_profile import build_lab_environment_profile

from lab_application.host.factory import create_lab_application
from lab_application.host.settings import LabApplicationSettings

load_dotenv()

# Direct ``uvicorn.run`` below is development serving: a strict profile (LAB_BACKEND_ENV=prod with a
# secrets backend) is refused here instead of being built and served.
_settings = LabApplicationSettings.from_env()
refuse_strict_development_serving(
    entrypoint="lab_application.host.main",
    execution_mode=build_lab_environment_profile(_settings).execution_mode,
)

app = create_lab_application(settings=_settings)


def run() -> None:
    import uvicorn

    host = os.environ.get("LAB_BACKEND_HOST", "127.0.0.1")
    port = int(os.environ.get("LAB_BACKEND_PORT", "8090"))
    reload = os.environ.get("LAB_BACKEND_RELOAD", "").strip().lower() in {"1", "true", "yes"}
    uvicorn.run(
        "lab_application.host.main:app",
        host=host,
        port=port,
        reload=reload,
    )


if __name__ == "__main__":
    run()
