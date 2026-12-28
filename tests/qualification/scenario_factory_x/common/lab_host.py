# © Artur Czarnecki. All rights reserved.

"""LAB host process of a development check: the real host with the local TEST identity provider.

It adds one read-only route, ``/lab/lifecycle``, because the public door has no operation that
returns the lifecycle stream. It exists only in this test process, on the loopback interface.
"""

# The host imports itself by its application name, which only the run's path resolves.
# pyright: reportMissingImports=false

from __future__ import annotations

import logging
import sys


def main(port: int) -> None:
    import uvicorn
    from agents.scenario_factory.persistence.lifecycle import LifecycleStore
    from agents.scenario_factory.persistence.scope import SfxScope

    from scenario_studio_application.host.composition import compose_ports
    from scenario_studio_application.host.factory import create_scenario_studio_application
    from scenario_studio_application.host.resources import build_host_resources
    from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
    from scenario_studio_application.manifest import build_scenario_studio_manifest
    from scenario_studio_application.tests.support import FakeIdentityProvider

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = ScenarioStudioApplicationSettings.from_env()
    environment = build_scenario_studio_manifest().environment
    if environment is None:
        raise RuntimeError("the scenario_studio manifest declares no environment")
    built = build_host_resources(settings, environment)
    app = create_scenario_studio_application(
        settings=settings, resources=built.resources, identity_provider=FakeIdentityProvider()
    )
    records = compose_ports(built.resources, workspace_root=None, job_worker_principal_id=None).records
    if records is not None:
        lifecycle = LifecycleStore(records)

        def history(workspace: str, scenario: str) -> list[dict[str, object]]:
            scope = SfxScope(settings.require_host_tenant(), workspace)
            return [event.model_dump(mode="json", by_alias=True) for event in lifecycle.history(scope, scenario)]

        app.add_api_route("/lab/lifecycle", history, methods=["GET"])
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main(int(sys.argv[1]))
