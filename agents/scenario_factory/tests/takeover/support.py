# © Artur Czarnecki. All rights reserved.

"""Test-only synthetic description and helpers of the takeover."""

from __future__ import annotations

from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.intake import IntakeScope
from agents.scenario_factory.takeover.records import ScenarioTakeoverRecord
from agents.scenario_factory.takeover.service import Description, take_over_text

SCOPE = IntakeScope(tenant_id="tenant-a", workspace_id="ws-1", mission_id="mission-1")
PERSON = PrincipalRef(principal_id="user:tester", actor_kind="HUMAN")

DESCRIPTION = """\
# Returns handling

Status: draft.

## A. SCENARIO

### Real problem

Returned goods wait for weeks before money is paid back.

### Who has the problem

- Customers
- The returns clerk

### Inputs

- Return request form

### Business rules

| Rule | Detail |
|---|---|
| Refund window | thirty days |

### Integrations

- Order system, read only

### Step-by-step story

_To be qualified._

### PASS

The refund of 100 is booked.

## C. INTERGRAX FIT

### Inputs

Something about the platform.

```text
A -> B
```
"""


def description(
    text: str = DESCRIPTION, *, source_id: str = "returns.md", origin: str = "docs/returns.md"
) -> Description:
    return Description(source_id=source_id, origin=origin, content=text.encode("utf-8"))


def take(*documents: Description) -> ScenarioTakeoverRecord:
    return take_over_text(
        scope=SCOPE, scenario_name="returns_handling", given_by=PERSON, documents=documents or (description(),)
    )
