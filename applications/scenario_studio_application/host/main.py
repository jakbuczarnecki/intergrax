# © Artur Czarnecki. All rights reserved.

"""ASGI entry: ``uvicorn scenario_studio_application.host.main:app --host 127.0.0.1 --port 8097``."""

from __future__ import annotations

from dotenv import load_dotenv

from scenario_studio_application.host.factory import create_scenario_studio_application

load_dotenv()

app = create_scenario_studio_application()
