# © Artur Czarnecki. All rights reserved.

"""Platform command set bound to the Tier-0 CLI (``intergrax.cli.platform_commands``)."""

from __future__ import annotations

import argparse

from intergrax.applications.cli import apps, doctor_diff_app, doctor_health_app, envs, init_project


class ApplicationCliCommandSet:
    def register_parsers(self, sub: argparse._SubParsersAction) -> None:
        apps.register_parser(sub)
        envs.register_parser(sub)
        init_project.register_parser(sub)

    def register_doctor_parsers(self, sub: argparse._SubParsersAction) -> None:
        doctor_diff_app.register_parser(sub)
        doctor_health_app.register_parser(sub)


APPLICATION_CLI_COMMANDS = ApplicationCliCommandSet()

__all__ = ["APPLICATION_CLI_COMMANDS", "ApplicationCliCommandSet"]
