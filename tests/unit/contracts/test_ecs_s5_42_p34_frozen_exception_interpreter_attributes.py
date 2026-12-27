# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P34: frozen dataclass exceptions must survive ``contextlib`` context managers.

``contextlib`` assigns ``exc.__traceback__`` in Python code; a bare ``@dataclass(frozen=True)`` exception
refuses it and the caller receives ``FrozenInstanceError`` instead of the exception (for the HITL pause
exceptions: a failed run instead of a pause).
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import pytest
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id, mint_run_id
from intergrax.contracts.execution_intake import CanonicalExecutionInvocationFailed
from intergrax.contracts.frozen_exception import INTERPRETER_OWNED_EXCEPTION_ATTRIBUTES
from intergrax.rag.retrieval.retrieval_errors import RetrievalError, RetrievalErrorKind
from intergrax.runtime.execution.suspended_operation.pause_required import (
    ExecutionSuspendedWorkPauseRequired,
)
from intergrax.runtime.nexus.errors.declarative_policy_violation_error import (
    DeclarativePolicyHitlRequiredError,
    DeclarativePolicyViolationError,
)
from intergrax.runtime.nexus.errors.output_validation_error import OutputValidationError
from intergrax.runtime.nexus.errors.tool_scope_violation_error import (
    ToolHostTenantViolationError,
    ToolScopeViolationError,
)
from intergrax.runtime.nexus.tools.agent_governance_approval_pause_bridge import (
    AgentGovernanceApprovalPauseRequired,
)
from intergrax.runtime.nexus.tools.declarative_policy_hitl_bridge import (
    DeclarativeHitlCandidateStatus,
    DeclarativeHitlGrantCandidateMismatch,
    DeclarativePolicyHitlPauseRequired,
)
from intergrax.runtime.nexus.tools.mse_governed_continuation_hitl_bridge import (
    GovernedContinuationHitlPauseRequired,
)
from intergrax.runtime.sandbox.isolation_errors import (
    SandboxIsolationFailureReason,
    SandboxIsolationRequiredError,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PRODUCT_ROOTS = ("intergrax", "agents", "applications")
_PROOF_ROOTS = ("platform_proofs",)


class _Opaque:
    """Hashable stand-in for a payload object the exception only carries."""


def _canonical_failed() -> BaseException:
    return CanonicalExecutionInvocationFailed(
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )


def _retrieval() -> BaseException:
    return RetrievalError(kind=RetrievalErrorKind.UNKNOWN, message="boom")


def _suspended() -> BaseException:
    return ExecutionSuspendedWorkPauseRequired(
        governed_request=_Opaque(),  # type: ignore[arg-type]
        descriptor=_Opaque(),  # type: ignore[arg-type]
        mse_governed_pause=_Opaque(),  # type: ignore[arg-type]
    )


def _dp_violation() -> BaseException:
    return DeclarativePolicyViolationError("r", "a", "t", ("rule",), ("why",))


def _dp_hitl_required() -> BaseException:
    return DeclarativePolicyHitlRequiredError("r", "a", "t", ("rule",), ("why",))


def _output_validation() -> BaseException:
    return OutputValidationError("r", "code", "message")


def _tool_scope() -> BaseException:
    return ToolScopeViolationError("r", "a", "t")


def _tool_host_tenant() -> BaseException:
    return ToolHostTenantViolationError("r", "a", "t", "reason")


def _agent_governance_pause() -> BaseException:
    return AgentGovernanceApprovalPauseRequired(signal=_Opaque())  # type: ignore[arg-type]


def _dp_hitl_pause() -> BaseException:
    return DeclarativePolicyHitlPauseRequired(
        signal=_Opaque(),  # type: ignore[arg-type]
        governance=_Opaque(),  # type: ignore[arg-type]
        pending=_Opaque(),  # type: ignore[arg-type]
    )


def _grant_mismatch() -> BaseException:
    return DeclarativeHitlGrantCandidateMismatch(
        status=next(iter(DeclarativeHitlCandidateStatus)),
        task_id="task",
    )


def _mse_pause() -> BaseException:
    return GovernedContinuationHitlPauseRequired(
        governed_continuation_request=_Opaque(),  # type: ignore[arg-type]
        governance=_Opaque(),  # type: ignore[arg-type]
    )


def _sandbox_isolation() -> BaseException:
    return SandboxIsolationRequiredError("r", "a", "t", next(iter(SandboxIsolationFailureReason)))


_FACTORIES: tuple[Callable[[], BaseException], ...] = (
    _canonical_failed,
    _retrieval,
    _suspended,
    _dp_violation,
    _dp_hitl_required,
    _output_validation,
    _tool_scope,
    _tool_host_tenant,
    _agent_governance_pause,
    _dp_hitl_pause,
    _grant_mismatch,
    _mse_pause,
    _sandbox_isolation,
)


@contextmanager
def _sync_scope() -> Iterator[None]:
    yield


@asynccontextmanager
async def _async_scope() -> AsyncIterator[None]:
    yield


@pytest.mark.parametrize("factory", _FACTORIES, ids=lambda f: f.__name__)
def test_the_same_exception_object_crosses_a_sync_context_manager(factory: Callable[[], BaseException]) -> None:
    exc = factory()
    with pytest.raises(type(exc)) as caught:
        with _sync_scope():
            raise exc
    assert caught.value is exc
    assert exc.__traceback__ is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", _FACTORIES, ids=lambda f: f.__name__)
async def test_the_same_exception_object_crosses_an_async_context_manager(
    factory: Callable[[], BaseException],
) -> None:
    exc = factory()
    with pytest.raises(type(exc)) as caught:
        async with _async_scope():
            raise exc
    assert caught.value is exc
    assert exc.__traceback__ is not None


@pytest.mark.parametrize("factory", _FACTORIES, ids=lambda f: f.__name__)
def test_declared_fields_stay_immutable_and_the_instance_stays_hashable(
    factory: Callable[[], BaseException],
) -> None:
    exc = factory()
    for field in dataclasses.fields(exc):  # type: ignore[arg-type]
        with pytest.raises(dataclasses.FrozenInstanceError):
            exc.__setattr__(field.name, None)
        with pytest.raises(dataclasses.FrozenInstanceError):
            exc.__delattr__(field.name)
    assert isinstance(hash(exc), int)
    assert hash(exc) == hash(exc)


@pytest.mark.parametrize("factory", _FACTORIES, ids=lambda f: f.__name__)
def test_interpreter_owned_attributes_can_be_set(factory: Callable[[], BaseException]) -> None:
    exc = factory()
    cause = ValueError("cause")
    exc.__cause__ = cause
    exc.__context__ = cause
    exc.__suppress_context__ = True
    exc.__traceback__ = None
    exc.add_note("note")
    assert exc.__cause__ is cause
    assert exc.__context__ is cause
    assert exc.__suppress_context__ is True
    assert exc.__notes__ == ["note"]
    assert INTERPRETER_OWNED_EXCEPTION_ATTRIBUTES >= {"__traceback__", "__notes__"}


def test_two_equal_instances_still_compare_and_hash_equal() -> None:
    first = OutputValidationError("r", "code", "message")
    second = OutputValidationError("r", "code", "message")
    assert first == second
    assert hash(first) == hash(second)
    assert str(first) == "[code] message (run_id=r)"
    assert repr(first).startswith("OutputValidationError(")


# --- repository check: no frozen dataclass exception without the fix -------------------------------


def _decorator_name(node: ast.expr) -> str:
    target = node.func if isinstance(node, ast.Call) else node
    if isinstance(target, ast.Attribute):
        return target.attr
    return target.id if isinstance(target, ast.Name) else ""


def _is_frozen_dataclass(node: ast.ClassDef) -> bool:
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Call) and _decorator_name(decorator) == "dataclass":
            for keyword in decorator.keywords:
                if keyword.arg == "frozen" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True:
                    return True
    return False


def _base_name(node: ast.expr) -> str:
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ast.unparse(node)


def _product_classes(roots: tuple[str, ...] = _PRODUCT_ROOTS) -> dict[str, list[tuple[str, ast.ClassDef]]]:
    classes: dict[str, list[tuple[str, ast.ClassDef]]] = {}
    for root in roots:
        for path in sorted((_REPO_ROOT / root).rglob("*.py")):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            except SyntaxError:  # pragma: no cover - not product code
                continue
            rel = path.relative_to(_REPO_ROOT).as_posix()
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    classes.setdefault(node.name, []).append((rel, node))
    return classes


def _is_exception_name(name: str, classes: dict[str, list[tuple[str, ast.ClassDef]]], seen: frozenset[str]) -> bool:
    builtin = builtins.__dict__.get(name)
    if isinstance(builtin, type) and issubclass(builtin, BaseException):
        return True
    if name in seen:
        return False
    return any(
        _is_exception_name(_base_name(base), classes, seen | {name})
        for _rel, node in classes.get(name, [])
        for base in node.bases
    )


def _frozen_dataclass_exceptions(roots: tuple[str, ...] = _PRODUCT_ROOTS) -> dict[str, str]:
    classes = _product_classes(roots)
    found: dict[str, str] = {}
    for name, entries in classes.items():
        for rel, node in entries:
            if _is_frozen_dataclass(node) and _is_exception_name(name, classes, frozenset()):
                found[f"{rel}::{name}"] = ",".join(_decorator_name(d) for d in node.decorator_list)
    return found


def test_every_frozen_dataclass_exception_in_the_product_tree_carries_interpreter_settable() -> None:
    found = _frozen_dataclass_exceptions()
    assert found, "the scan must find the known frozen dataclass exceptions"
    missing = sorted(key for key, decorators in found.items() if "interpreter_settable" not in decorators.split(","))
    assert not missing, (
        "frozen dataclass exceptions without @interpreter_settable (contextlib would raise "
        f"FrozenInstanceError instead of the exception): {missing}"
    )


def test_every_frozen_dataclass_exception_in_platform_proofs_carries_interpreter_settable() -> None:
    found = _frozen_dataclass_exceptions(_PRODUCT_ROOTS + _PROOF_ROOTS)
    proof_found = {key: value for key, value in found.items() if key.startswith("platform_proofs/")}
    assert proof_found, "the scan must reach platform_proofs and find its frozen dataclass exceptions"
    missing = sorted(
        key for key, decorators in proof_found.items() if "interpreter_settable" not in decorators.split(",")
    )
    assert not missing, (
        "frozen dataclass exceptions in platform_proofs without @interpreter_settable (contextlib would raise "
        f"FrozenInstanceError instead of the exception): {missing}"
    )


def test_the_parametrized_classes_are_exactly_the_frozen_dataclass_exceptions_of_the_product_tree() -> None:
    covered = {type(factory()).__name__ for factory in _FACTORIES}
    scanned = {key.split("::", 1)[1] for key in _frozen_dataclass_exceptions()}
    assert covered == scanned
