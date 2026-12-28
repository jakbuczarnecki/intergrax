# © Artur Czarnecki. All rights reserved.

"""LAB host process of a development check: the real host with the local TEST identity provider."""

from __future__ import annotations

import logging
import sys


def main(port: int) -> None:
    import uvicorn

    from scenario_studio_application.host.factory import create_scenario_studio_application
    from scenario_studio_application.tests.support import FakeIdentityProvider

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    uvicorn.run(
        create_scenario_studio_application(identity_provider=FakeIdentityProvider()),
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
