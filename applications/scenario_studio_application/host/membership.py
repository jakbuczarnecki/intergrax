# © Artur Czarnecki. All rights reserved.

"""Local operator command: the first workspace membership of an installation.

``python -m scenario_studio_application.host.membership --tenant T --workspace W --principal P``
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from intergrax.collaborative_work.persistence import open_sqlite_collaborative_work_repositories
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole

from scenario_studio_application.host.resources import collaborative_work_db
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.operation.errors import OperationRefused
from scenario_studio_application.operation.store_access import open_data_dir


def add_membership(data_dir: str, *, tenant_id: str, workspace_id: str, principal_id: str, role: str) -> str:
    """Create the membership once; an existing one is reported and never changed."""
    repositories = open_sqlite_collaborative_work_repositories(str(collaborative_work_db(data_dir)))
    try:
        memberships = repositories.core.membership
        existing = memberships.get_for_principal(
            tenant_id=tenant_id, workspace_id=workspace_id, principal_id=principal_id
        )
        if existing is not None:
            return f"unchanged: {principal_id} is already {existing.role.value} ({existing.status.value})"
        memberships.create(
            CreateWorkspaceMembershipCommand(
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                membership_id=f"membership-{principal_id}",
                principal_id=principal_id,
                role=WorkspaceMembershipRole(role),
                status=MembershipStatus.ACTIVE,
            )
        )
        return f"created: {principal_id} is {role} of {workspace_id}"
    finally:
        repositories.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scenario_studio_application.host.membership")
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--principal", required=True)
    parser.add_argument(
        "--role", default=WorkspaceMembershipRole.MEMBER.value, choices=[r.value for r in WorkspaceMembershipRole]
    )
    args = parser.parse_args(argv)
    settings = ScenarioStudioApplicationSettings.from_env()
    try:
        host_tenant_id = settings.require_host_tenant()
    except RuntimeError as error:
        parser.error(str(error))
    if args.tenant != host_tenant_id:
        parser.error("--tenant must be the host tenant (SCENARIO_STUDIO_HOST_TENANT_ID)")
    data_dir = settings.data_dir
    if data_dir is None:
        parser.error("SCENARIO_STUDIO_DATA_DIR is not set")
    try:
        release = open_data_dir(data_dir)
    except OperationRefused as refused:
        parser.error(f"{refused.code}: {refused}")
    try:
        print(
            add_membership(
                data_dir,
                tenant_id=args.tenant,
                workspace_id=args.workspace,
                principal_id=args.principal,
                role=args.role,
            )
        )
    finally:
        release()
    return 0


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    raise SystemExit(main())
