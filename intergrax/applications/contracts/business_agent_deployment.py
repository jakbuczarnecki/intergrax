# © Artur Czarnecki. All rights reserved.

"""Business-agent deployment setting, owned by the application side (EDER-D-0125, D-05).

The generic ``HostDeploymentProfile`` declares no product field. The key below rides on it as a
product-owned flat scalar entry (``extra="allow"``), exactly like the LKW keys; this model is the only place
that knows its name and validates it. Absent key means disabled.
"""

from __future__ import annotations

from typing import Final, Self

from pydantic import BaseModel, ConfigDict

from intergrax.applications.contracts.environment_profile import HostDeploymentProfile

BUSINESS_AGENTS_DEPLOY_KEY: Final = "business_agents_deploy_enabled"
_KEY_PREFIX: Final = "business_agents_"


class BusinessAgentDeployment(BaseModel):
    """Business-agent deployment keys carried on the generic host deployment profile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    business_agents_deploy_enabled: bool = False

    @classmethod
    def from_host_deployment(cls, deployment: HostDeploymentProfile) -> Self:
        """Read and validate the business-agent keys; an unknown ``business_agents_`` key fails closed."""
        extras = deployment.model_extra or {}
        return cls.model_validate({key: value for key, value in extras.items() if key.startswith(_KEY_PREFIX)})

    def to_host_deployment(self) -> HostDeploymentProfile:
        """The generic profile carrying these keys as flat product-owned entries."""
        return HostDeploymentProfile.model_validate(self.model_dump())


__all__ = ["BUSINESS_AGENTS_DEPLOY_KEY", "BusinessAgentDeployment"]
