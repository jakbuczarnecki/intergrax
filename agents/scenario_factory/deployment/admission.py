# © Artur Czarnecki. All rights reserved.

"""Consumption of the admission decision (HP-4): read, checked, never issued, widened or renewed."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from ..contracts import PackageIdentity
from .contracts import AdmissionDecisionView, DeploymentEnvironment
from .errors import DeploymentRefused


class AdmissionDecisionSource(Protocol):
    """The admission owner's side. It answers with the decision as it stands now, or ``None``."""

    def current(self, decision_id: str) -> AdmissionDecisionView | None: ...


class AdmissionGate:
    """Refuses everything but the exact version, tenant and environment a live decision names.

    Until OD-P-05 only a ``TEST`` decision for ``test_tenant_id`` in ``LAB`` passes.
    """

    def __init__(self, *, source: AdmissionDecisionSource, test_tenant_id: str) -> None:
        self._source = source
        self.test_tenant_id = test_tenant_id

    def require(
        self,
        decision_id: str,
        *,
        tenant_id: str,
        environment_class: DeploymentEnvironment,
        package: PackageIdentity,
        at: datetime,
    ) -> AdmissionDecisionView:
        decision = self._source.current(decision_id)
        where = f"decision {decision_id}"
        if decision is None or decision.decision_id != decision_id:
            raise DeploymentRefused(
                "sfx.deployment.decision_unknown", f"{where} is not known to its owner; name an issued decision"
            )
        if decision.revoked:
            raise DeploymentRefused("sfx.deployment.decision_revoked", f"{where} is revoked; ask for a new decision")
        issued, expires = datetime.fromisoformat(decision.issued_at), datetime.fromisoformat(decision.expires_at)
        if not issued <= at < expires:
            raise DeploymentRefused(
                "sfx.deployment.decision_expired",
                f"{where} is valid from {decision.issued_at} to {decision.expires_at}; ask for a new decision",
            )
        if decision.kind != "TEST":
            raise DeploymentRefused(
                "sfx.deployment.production_closed",
                f"{where} is a production admission; production composition waits for OD-P-05",
            )
        if tenant_id != self.test_tenant_id or environment_class != "LAB":
            raise DeploymentRefused(
                "sfx.deployment.test_decision_scope",
                f"{where} is a test decision; it composes only tenant {self.test_tenant_id} in LAB",
            )
        if decision.tenant_id != tenant_id:
            raise DeploymentRefused("sfx.deployment.decision_tenant", f"{where} names another tenant than {tenant_id}")
        if decision.environment_class != environment_class:
            raise DeploymentRefused(
                "sfx.deployment.decision_environment", f"{where} does not name the environment {environment_class}"
            )
        if decision.package.package_id != package.package_id:
            raise DeploymentRefused("sfx.deployment.decision_package", f"{where} names another package")
        if decision.package.package_version != package.package_version:
            raise DeploymentRefused(
                "sfx.deployment.decision_version",
                f"{where} names version {decision.package.package_version}, not {package.package_version}",
            )
        if decision.package.package_checksum != package.package_checksum:
            raise DeploymentRefused(
                "sfx.deployment.decision_digest", f"{where} names another digest than {package.package_checksum}"
            )
        return decision
