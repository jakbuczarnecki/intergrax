"""PaymentWorkflowPort wiring through the external boundary."""

from __future__ import annotations

import pytest
from platform_proofs.scenarios.enterprise_payment_uncertainty_recovery.application.observability import (
    RecordingScenarioApplicationObservability,
)
from platform_proofs.scenarios.enterprise_payment_uncertainty_recovery.application.services.enterprise_payment_workflow import (  # noqa: E501
    EnterprisePaymentWorkflowService,
)
from platform_proofs.scenarios.enterprise_payment_uncertainty_recovery.application.tracing.port import (
    ScenarioExecutionTraceStepId,
)
from platform_proofs.scenarios.enterprise_payment_uncertainty_recovery.application.tracing.recorder import (
    RecordingScenarioExecutionTrace,
)
from platform_proofs.scenarios.enterprise_payment_uncertainty_recovery.external_payment.adapters.in_memory_persistence import (  # noqa: E501
    InMemoryExternalRealityStore,
)
from platform_proofs.scenarios.enterprise_payment_uncertainty_recovery.external_payment.adapters.scenario_payment_workflow import (  # noqa: E501
    ScenarioExternalPaymentWorkflow,
)
from platform_proofs.scenarios.enterprise_payment_uncertainty_recovery.external_payment.services.capture_service import (  # noqa: E501
    ExternalPaymentCaptureService,
)
from platform_proofs.scenarios.enterprise_payment_uncertainty_recovery.lab.tracing_scope import (
    mint_lab_scenario_execution_trace_scope,
)
from platform_proofs.scenarios.enterprise_payment_uncertainty_recovery.tests.support.lab_ports import (
    LabReferenceOrderAccess,
)

pytestmark = pytest.mark.unit


def test_application_workflow_uses_external_boundary(valid_execution_context, lab_references) -> None:
    store = InMemoryExternalRealityStore()
    capture = ExternalPaymentCaptureService(store)
    execution_trace = RecordingScenarioExecutionTrace(
        scope=mint_lab_scenario_execution_trace_scope(
            correlation_id=lab_references.payment_intent_reference,
            scenario_id=valid_execution_context.scenario_id,
            variant_id=valid_execution_context.variant_id,
        ),
    )
    payment_port = ScenarioExternalPaymentWorkflow(capture, execution_trace=execution_trace)
    service = EnterprisePaymentWorkflowService(
        order_access=LabReferenceOrderAccess(lab_references),
        payment_workflow=payment_port,
        observability=RecordingScenarioApplicationObservability(),
        execution_trace=execution_trace,
    )
    outcome = service.execute(valid_execution_context)
    assert outcome.payment_request.intent_reference == lab_references.payment_intent_reference
    assert store.latest() is not None
    step_ids = [event.payload.step_id for event in execution_trace.snapshot()]
    assert ScenarioExecutionTraceStepId.EXTERNAL_PAYMENT_EFFECT_CREATED.value in step_ids
