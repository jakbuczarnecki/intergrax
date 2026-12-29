# © Artur Czarnecki. All rights reserved.

"""Drive the product only through its public door, the Studio HTTP API v1.

Human steps go through an injected ``HumanActions``. ``ConsoleHumanActions`` asks a person
and never answers by itself; ``ScriptedHumanActions`` is a development double and is refused
for a qualification run by ``RunBundle``.
"""

from __future__ import annotations

import getpass
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import batched
from typing import Any, Final, Literal, Protocol
from urllib.parse import urlsplit

import httpx
from agents.scenario_factory import contracts as c
from agents.scenario_factory.execution.runner import RUN_WALL_TIME_LIMIT_SECONDS
from agents.scenario_factory.mission.operations import MissionCommand
from agents.scenario_factory.services.lifecycle_read import LifecycleQuery

HumanKind = Literal["REAL_PERSON", "SCRIPTED_DOUBLE"]
_LOOPBACK: Final = ("127.0.0.1", "localhost", "::1")
_MAX_DISCOVERY_TURNS: Final = 60


class HumanStep(StrEnum):
    APPROVE_BLUEPRINT = "APPROVE_BLUEPRINT"
    SUBMIT_ENGINEERING = "SUBMIT_ENGINEERING"
    CERTIFY_SANDBOX = "CERTIFY_SANDBOX"
    RECORD_GRANT = "RECORD_GRANT"
    REVOKE_GRANT = "REVOKE_GRANT"


@dataclass(frozen=True)
class HumanConsent:
    """The token the deciding person authenticates with; it is never written to an artifact."""

    token: str = field(repr=False)


class HumanActions(Protocol):
    @property
    def kind(self) -> HumanKind: ...

    def answer(self, question_id: str, prompt: str) -> str: ...

    def consent(self, step: HumanStep, subject: Mapping[str, Any]) -> HumanConsent | None:
        """``None`` means the person did not agree; the step is then not taken."""
        ...

    def performed(self, step: HumanStep, subject: Mapping[str, Any]) -> bool:
        """The person does the step themselves and says so; the runner never does it for them."""
        ...


class HumanUnavailable(RuntimeError):
    """No person can be asked; nothing is answered in their place."""


class ConsoleHumanActions:
    """Asks on an interactive terminal. No default answer exists."""

    kind: HumanKind = "REAL_PERSON"

    def __init__(
        self,
        *,
        ask: Callable[[str], str] = input,
        ask_secret: Callable[[str], str] = getpass.getpass,
        interactive: Callable[[], bool] = lambda: sys.stdin.isatty(),
    ) -> None:
        self._ask = ask
        self._ask_secret = ask_secret
        self._interactive = interactive

    def _require_person(self) -> None:
        if not self._interactive():
            raise HumanUnavailable("a human step needs an interactive terminal")

    def answer(self, question_id: str, prompt: str) -> str:
        self._require_person()
        answer = self._ask(f"[{question_id}] {prompt}\n> ").strip()
        if not answer:
            raise HumanUnavailable(f"no answer was given to {question_id}")
        return answer

    def consent(self, step: HumanStep, subject: Mapping[str, Any]) -> HumanConsent | None:
        self._require_person()
        print(f"\n{step.value}\n{json.dumps(dict(subject), indent=1, default=str)}")
        if self._ask(f"Type {step.value} to agree, anything else declines\n> ").strip() != step.value:
            return None
        token = self._ask_secret("Your bearer token: ").strip()
        return HumanConsent(token) if token else None

    def performed(self, step: HumanStep, subject: Mapping[str, Any]) -> bool:
        self._require_person()
        print(f"\n{step.value}: do this yourself\n{json.dumps(dict(subject), indent=1, default=str)}")
        return self._ask(f"Type {step.value} after you have done it\n> ").strip() == step.value


class ScriptedHumanActions:
    """DEVELOPMENT DOUBLE: fixed answers and consents. Never a human decision."""

    kind: HumanKind = "SCRIPTED_DOUBLE"

    def __init__(
        self,
        tokens: Mapping[HumanStep, str],
        *,
        answer: str = "one line",
        answers: Mapping[str, str] | None = None,
    ) -> None:
        self._tokens = dict(tokens)
        self._answer = answer
        self._answers = dict(answers or {})

    def answer(self, question_id: str, prompt: str) -> str:
        return self._answers.get(question_id, self._answer)

    def performed(self, step: HumanStep, subject: Mapping[str, Any]) -> bool:
        return False  # a double performs no human act

    def consent(self, step: HumanStep, subject: Mapping[str, Any]) -> HumanConsent | None:
        token = self._tokens.get(step)
        return None if token is None else HumanConsent(token)


@dataclass(frozen=True)
class ApiReply:
    status: int
    body: Mapping[str, Any]


class Transport(Protocol):
    def post(
        self, operation: str, *, token: str, content: Mapping[str, Any], params: Mapping[str, str]
    ) -> ApiReply: ...


class HttpTransport:
    """Loopback only: the runners make no external call."""

    def __init__(self, base_url: str, *, timeout_seconds: float = RUN_WALL_TIME_LIMIT_SECONDS + 600) -> None:
        if urlsplit(base_url).hostname not in _LOOPBACK:
            raise ValueError("the Studio host of a run is on the loopback interface")
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds

    def post(self, operation: str, *, token: str, content: Mapping[str, Any], params: Mapping[str, str]) -> ApiReply:
        response = httpx.post(
            f"{self._base_url}/v1/sfx/{operation}",
            json=dict(content),
            params=dict(params),
            headers={"Authorization": f"Bearer {token}"},
            timeout=self._timeout,
        )
        try:
            data = response.json()
        except ValueError:
            data = {"raw": response.text[:500]}
        return ApiReply(response.status_code, data if isinstance(data, dict) else {"raw": data})


#: The intake limit of one request (``ScreeningLimits.max_sources``).
_SOURCES_PER_INTAKE = 20


class DriverStopped(RuntimeError):
    def __init__(self, step: str, code: str) -> None:
        super().__init__(f"stopped at {step}: {code}")
        self.step = step
        self.code = code


def _operator(inputs: FlowInputs) -> dict[str, str]:
    return {"principal_id": inputs.operator_principal, "actor_kind": "HUMAN"}


def record_ref(record: Mapping[str, Any], schema_id: str) -> dict[str, Any]:
    return {
        "artifact_id": record["artifact_id"],
        "version": record["version"],
        "schema_id": schema_id,
        "canonical_digest": record["canonical_digest"],
    }


@dataclass(frozen=True)
class FlowInputs:
    """Everything one scenario gives the factory. It comes from the REF data, not the factory."""

    tenant_id: str
    workspace_id: str
    scenario_id: str
    work_item_id: str
    operator_principal: str
    #: Fields of ``open_scenario``: problem text, language, domain, objective, criteria.
    open_fields: Mapping[str, Any]
    scenario_slug: str
    specification_edits: Mapping[str, Any]
    mission_id: str
    acceptance_truth: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    sources: Sequence[Mapping[str, Any]]
    claims: Sequence[Mapping[str, Any]]
    agents: Sequence[Mapping[str, Any]]
    tools: Sequence[Mapping[str, Any]]
    integration_adapter_ref: str
    metric_rules: Sequence[Mapping[str, Any]]
    candidate_id: str
    run_id: str
    created_at: str
    #: Prepared interview answers by question id. Only the development double reads them.
    discovery_answers: Mapping[str, str] = field(default_factory=dict)


@dataclass
class FlowResult:
    #: Product records by step name, only for steps the product accepted.
    records: dict[str, Any] = field(default_factory=dict)
    stopped_at: str | None = None
    stop_code: str | None = None
    #: The lifecycle stream of the scenario; ``None`` when it was not read, never an empty one.
    lifecycle: tuple[Mapping[str, Any], ...] | None = None
    #: Why ``lifecycle`` is ``None``.
    lifecycle_gap: str | None = "lifecycle_read was not called"
    #: Specification-validation verdicts, oldest first, as the same read returns them.
    validations: tuple[Mapping[str, Any], ...] = ()


class StudioDriver:
    def __init__(
        self,
        transport: Transport,
        *,
        workspace_id: str,
        scenario_id: str,
        operator_token: str,
        humans: HumanActions,
    ) -> None:
        self._transport = transport
        self._workspace_id = workspace_id
        self._scenario_id = scenario_id
        self._operator_token = operator_token
        self.humans = humans
        #: Operation, status and refusal code of every call; no token and no payload.
        self.trace: list[dict[str, Any]] = []

    def call(
        self,
        operation: str,
        body: Mapping[str, Any],
        *,
        token: str | None = None,
        scoped: bool = True,
        level: str | None = None,
        sealed: bool = False,
    ) -> ApiReply:
        """``sealed`` posts ``body`` as it is: a sealed record takes no added member."""
        content: dict[str, Any] = dict(body) if sealed else {"workspace_id": self._workspace_id, **body}
        if scoped and not sealed:
            content["scenario_id"] = self._scenario_id
        params = {"workspace": self._workspace_id}
        if level:
            params["level"] = level
        reply = self._transport.post(operation, token=token or self._operator_token, content=content, params=params)
        error = reply.body.get("sfx.error")
        code = None
        if reply.status != 200:
            code = str(error.get("code")) if isinstance(error, Mapping) else f"http.{reply.status}"
        self.trace.append({"operation": operation, "status": reply.status, "code": code})
        return reply

    def record(self, operation: str, body: Mapping[str, Any], **options: Any) -> Any:
        """The ``record`` of an accepted call; a refusal stops the flow."""
        reply = self.call(operation, body, **options)
        if reply.status != 200 or "record" not in reply.body:
            raise DriverStopped(operation, str(self.trace[-1]["code"] or "no_record"))
        return reply.body["record"]

    def attempt(self, operation: str, body: Mapping[str, Any], **options: Any) -> Any:
        """Like ``record`` for a step the flow can go on without; refusals stay in the trace."""
        reply = self.call(operation, body, **options)
        return reply.body.get("record") if reply.status == 200 else None

    def consent(self, step: HumanStep, subject: Mapping[str, Any]) -> str:
        consent = self.humans.consent(step, subject)
        if consent is None:
            raise DriverStopped(step.value, "human.declined")
        return consent.token

    def run_flow(self, inputs: FlowInputs) -> FlowResult:
        """Problem statement to evaluated scaffold run. A refusal ends it, honestly recorded."""
        return self._run(inputs, self._scaffold_job)

    def run_agentic_flow(self, inputs: FlowInputs) -> FlowResult:
        """The same flow in agentic mode; the submit and the delivery are acts of a person."""
        return self._run(inputs, self._agentic_job)

    def _run(self, inputs: FlowInputs, job: Callable[[FlowInputs, dict[str, Any]], str]) -> FlowResult:
        result = FlowResult()
        try:
            self._design(inputs, result.records)
            self._plan(inputs, result.records)
            self._evaluate_job(inputs, result.records, job(inputs, result.records))
        except DriverStopped as stopped:
            result.stopped_at, result.stop_code = stopped.step, stopped.code
        if "mission" in result.records:
            self._read_mission_status(inputs, result.records)
        self._read_lifecycle(inputs, result)
        return result

    def _read_mission_status(self, inputs: FlowInputs, out: dict[str, Any]) -> None:
        """The product's own list of pauses, stops and escalations of the mission."""
        command = MissionCommand.sealed(
            tenant_id=inputs.tenant_id,
            scenario_id=inputs.scenario_id,
            mission_id=inputs.mission_id,
            work_item_id=inputs.work_item_id,
            reason="read the mission status of this run",
        ).model_dump(mode="json", by_alias=True)
        status = self.attempt("mission_status", command, sealed=True)
        if status is not None:
            out["mission_status"] = status

    def _read_lifecycle(self, inputs: FlowInputs, result: FlowResult) -> None:
        """Read as the operator, an ordinary workspace member. A gap stays a gap with its reason."""
        query = LifecycleQuery.sealed(
            tenant_id=inputs.tenant_id, workspace_id=inputs.workspace_id, scenario_id=inputs.scenario_id
        ).model_dump(mode="json")
        try:
            reply = self.call("lifecycle_read", query, sealed=True)
        except (httpx.HTTPError, ValueError) as error:
            result.lifecycle_gap = f"lifecycle_read failed: {type(error).__name__}"
            return
        record = reply.body.get("record")
        if reply.status != 200 or not isinstance(record, Mapping):
            result.lifecycle_gap = f"lifecycle_read refused: {self.trace[-1]['code'] or 'no_record'}"
            return
        events, validations = record.get("events"), record.get("specification_validations")
        if not isinstance(events, list) or not isinstance(validations, list):
            result.lifecycle_gap = "lifecycle_read returned an incomplete record"
            return
        result.validations = tuple(validations)
        if not events:
            result.lifecycle_gap = "lifecycle_read returned no lifecycle event"
            return
        result.lifecycle, result.lifecycle_gap = tuple(events), None

    def _design(self, inputs: FlowInputs, out: dict[str, Any]) -> None:
        out["scenario"] = self.record("open_scenario", {"work_item_id": inputs.work_item_id, **inputs.open_fields})
        view = self.record("discovery_turn", {"action": "START"})
        for _ in range(_MAX_DISCOVERY_TURNS):
            question = view.get("next_question_id")
            if not question:
                break
            answer = self.humans.answer(question, str(view.get("next_question_text") or ""))
            view = self.record("discovery_turn", {"action": "ANSWER", "question_id": question, "answer": answer})
        else:
            raise DriverStopped("discovery_turn", "discovery.not_finished")
        spec = out["specification"] = self.record(
            "store_specification",
            {"scenario_slug": inputs.scenario_slug, "edits": dict(inputs.specification_edits)},
        )
        truth = out["acceptance_truth"] = dict(inputs.acceptance_truth(spec))
        out["mission"] = self.record(
            "store_mission",
            {"mission_id": inputs.mission_id, "execution_mode": "MANUAL", "acceptance_truth": truth},
        )
        replies = [
            self.attempt(
                "intake_sources",
                {"mission_id": inputs.mission_id, "sources": [dict(item) for item in batch]},
            )
            for batch in batched(inputs.sources, _SOURCES_PER_INTAKE)
        ]
        # A refused batch is the one that is reported; the trace holds every reply.
        out["intake"] = None if None in replies else replies[-1]
        blueprint = out["blueprint"] = self.record(
            "store_blueprint",
            {
                "claims": [dict(item) for item in inputs.claims],
                "agents": [dict(item) for item in inputs.agents],
                "tools": [dict(item) for item in inputs.tools],
            },
        )
        blueprint_ref = record_ref(blueprint, "sfx.scenario_blueprint.v1")
        approver = self.consent(
            HumanStep.APPROVE_BLUEPRINT,
            {"blueprint_ref": blueprint_ref, "scenario_id": inputs.scenario_id},
        )
        out["approval"] = self.record(
            "approve_blueprint",
            {
                "blueprint_ref": blueprint_ref,
                "reviewed_digest": blueprint["canonical_digest"],
                "reason": "SIMULATED approval of the qualification run.",
            },
            token=approver,
        )
        integrations = [
            {
                "integration_id": item["integration_id"],
                "kind": "FIXTURE_ADAPTER",
                "adapter_ref": inputs.integration_adapter_ref,
                "settings": {},
                "secret_refs": [],
                "network_egress": {"mode": "DENY_ALL", "allowlist": []},
                "prod_q_required": False,
            }
            for item in spec.get("integrations_required", [])
        ]
        out["integration_plan"] = self.attempt(
            "store_integration_plan", {"blueprint_ref": blueprint_ref, "integrations": integrations}
        )

    def _plan(self, inputs: FlowInputs, out: dict[str, Any]) -> None:
        spec, blueprint, approval = out["specification"], out["blueprint"], out["approval"]
        out["test_plan"] = self.record(
            "plan_tests",
            {
                "approval_ref": approval["binding_id"],
                "planning": {
                    "specification": spec,
                    "blueprint": blueprint,
                    "acceptance_truth": out["acceptance_truth"],
                    "created_at": inputs.created_at,
                    "created_by": _operator(inputs),
                },
            },
            scoped=False,
        )

    def _handoff(
        self, inputs: FlowInputs, out: Mapping[str, Any], mode: str, draft: Mapping[str, Any] | None
    ) -> dict[str, Any]:
        blueprint = out["blueprint"]
        return c.EngineeringHandoffRequest.sealed(
            tenant_id=inputs.tenant_id,
            workspace_id=inputs.workspace_id,
            work_item_id=inputs.work_item_id,
            scenario_id=inputs.scenario_id,
            artifact_id=f"sfx:{inputs.scenario_id}:handoff-1",
            version=1,
            created_at=inputs.created_at,
            created_by=_operator(inputs),
            blueprint_ref=record_ref(blueprint, "sfx.scenario_blueprint.v1"),
            blueprint_digest=blueprint["canonical_digest"],
            approval_ref=out["approval"]["binding_id"],
            mode=mode,
            workspace_path=blueprint["workspace_path"],
            sef_intent_draft=draft,
        ).model_dump(mode="json")

    def _scaffold_job(self, inputs: FlowInputs, out: dict[str, Any]) -> str:
        blueprint = out["blueprint"]
        handoff = self._handoff(inputs, out, "DETERMINISTIC_SCAFFOLD", None)
        submitter = self.consent(
            HumanStep.SUBMIT_ENGINEERING,
            {"blueprint_digest": blueprint["canonical_digest"], "handoff_digest": handoff["canonical_digest"]},
        )
        out["handoff"] = handoff
        job = out["job"] = self.record("submit_engineering", {"request": handoff}, token=submitter, scoped=False)
        job_id = job["artifact_id"].rsplit(":", 1)[1]
        self.record("run_job", {"job_id": job_id})
        out["job"] = self.record("show_job", {"job_id": job_id})
        return job_id

    def _agentic_job(self, inputs: FlowInputs, out: dict[str, Any]) -> str:
        """Draft, wait for the person to submit, read the delivery once. Nothing is polled."""
        refs = {
            "specification_ref": record_ref(out["specification"], "sfx.business_scenario_specification.v1"),
            "test_plan_ref": record_ref(out["test_plan"], "sfx.scenario_test_plan.v1"),
        }
        draft = out["intent_draft"] = self.record(
            "prepare_engineering_draft",
            {
                "approval_ref": out["approval"]["binding_id"],
                "blueprint_ref": record_ref(out["blueprint"], "sfx.scenario_blueprint.v1"),
                **refs,
            },
        )
        handoff = out["handoff"] = self._handoff(inputs, out, "AGENTIC_ENGINEERING", draft)
        submit = {"workspace_id": inputs.workspace_id, "request": handoff, **refs}
        if not self.humans.performed(
            HumanStep.SUBMIT_ENGINEERING, {"operation": "sfx.submit_agentic_handoff", "body": submit}
        ):
            raise DriverStopped("submit_agentic_handoff", "human.not_performed")
        if self.humans.answer("agentic.delivery", "Type yes when the delivery is in place.") != "yes":
            raise DriverStopped("verify_delivery", "delivery.not_confirmed")
        view = out["delivery"] = self.record(
            "verify_delivery",
            {"handoff_request_ref": record_ref(handoff, "sfx.engineering_handoff_request.v1")},
        )
        if view["delivery_state"] != "SUCCEEDED" or not view.get("job"):
            raise DriverStopped("verify_delivery", f"delivery.{str(view['delivery_state']).lower()}")
        out["job"] = view["job"]
        return str(view["job"]["artifact_id"]).rsplit(":", 1)[1]

    def _evaluate_job(self, inputs: FlowInputs, out: dict[str, Any], job_id: str) -> None:
        blueprint, plan = out["blueprint"], out["test_plan"]
        out["safety"] = self.record("check_safety", {"job_id": job_id})
        out["sandbox"] = self.record(
            "run_sandbox",
            {
                "job_id": job_id,
                "run_id": inputs.run_id,
                "test_plan_ref": record_ref(plan, "sfx.scenario_test_plan.v1"),
            },
        )
        ids = {"job_id": job_id, "mission_id": inputs.mission_id, "candidate_id": inputs.candidate_id}
        out["metric_declaration"] = self.attempt(
            "declare_metrics",
            {
                "mission_id": inputs.mission_id,
                "work_item_id": inputs.work_item_id,
                "rules": [dict(item) for item in inputs.metric_rules],
            },
        )
        self.attempt("record_iteration", ids)
        out["verdict"] = self.record(
            "evaluate_run", {"run_id": inputs.run_id, "acceptance_truth": out["acceptance_truth"], **ids}
        )
        out["iteration"] = self.attempt("record_iteration", ids)
        out["run_report"] = self.attempt(
            "run_report",
            {
                "mission_id": inputs.mission_id,
                "candidate_id": inputs.candidate_id,
                "blueprint_ref": record_ref(blueprint, "sfx.scenario_blueprint.v1"),
                "run_id": inputs.run_id,
            },
        )
