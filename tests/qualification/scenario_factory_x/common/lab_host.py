# © Artur Czarnecki. All rights reserved.

"""LAB host process of a development check: the real host with the local TEST identity provider.

It adds one read-only route, ``/lab/doubles``, which names the test doubles composed here.
It exists only in this test process, on the loopback interface.
"""

# The host imports itself by its application name, which only the run's path resolves.
# pyright: reportMissingImports=false

from __future__ import annotations

import logging
import os
import sys
from dataclasses import replace
from typing import Any

from tests.qualification.scenario_factory_x.common.doubles import (
    DOUBLES_ROUTE,
    TEST_SCANNER,
    TEST_SCANNER_ENV,
)


def main(port: int) -> None:
    import uvicorn
    from agents.scenario_factory.services.ports import SfxPorts
    from agents.scenario_factory.tests.intake.support import MarkerScannerDouble

    from scenario_studio_application.host import factory
    from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
    from scenario_studio_application.tests.support import FakeIdentityProvider

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = ScenarioStudioApplicationSettings.from_env()
    doubles = [TEST_SCANNER] if os.environ.get(TEST_SCANNER_ENV) else []
    if doubles:
        product_ports = factory.compose_ports

        def with_double(*args: Any, **options: Any) -> SfxPorts:
            return replace(product_ports(*args, **options), malware_scanner=MarkerScannerDouble())

        factory.compose_ports = with_double
    app = factory.create_scenario_studio_application(settings=settings, identity_provider=FakeIdentityProvider())

    def composed() -> list[dict[str, str]]:
        return doubles

    app.add_api_route(DOUBLES_ROUTE, composed, methods=["GET"])
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main(int(sys.argv[1]))
