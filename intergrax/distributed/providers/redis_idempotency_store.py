# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""
Redis-backed IdempotencyStore implementation.

Composition root: ``intergrax.integrations.providers.key_value_cache.redis.create_redis_idempotency_store``.
"""

from __future__ import annotations

import base64
import pickle
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from intergrax.contracts.idempotency_store import (
    ClaimOutcome,
    ClaimResult,
    IdempotencyOperationConflictError,
    IdempotencyStore,
    IdempotencyStoredRecordUnreadableError,
    InvocationClaim,
    InvocationOperationIdentity,
    InvocationStatus,
    PreEffectSuspendedWorkRecoveryAuthority,
    assert_tool_idempotency_ledger_schema_version,
    validate_pre_effect_recovery_authority,
)
from intergrax.contracts.lease_claim import StaleClaimError
from intergrax.contracts.persistence_topology import PersistenceTopology
from intergrax.distributed.providers.redis_tenant_key import escape_tenant_key_part
from intergrax.tools.execution_models import ToolExecutionResult

_CLUSTER_REFUSAL = (
    "The claim for this tenant/key pair needs the current and the legacy ledger key in one script, which a "
    "Redis Cluster cannot run atomically; the claim is refused before any effect. Use a single-node Redis "
    "or a tenant id without ':' and '%'."
)


class RedisClusterLegacyGuardError(IdempotencyOperationConflictError):
    """The two-key legacy guard cannot run atomically on a Redis Cluster; the claim is refused.

    Raised before any ledger row is written, so no effect can start. It subclasses
    ``IdempotencyOperationConflictError`` so every caller that already refuses on a legacy-row conflict
    refuses here too.
    """


class RedisIdempotencyStore(IdempotencyStore):
    """
    Redis-backed implementation of IdempotencyStore.

    Ledger semantics: NONE -> STARTED (claim/lease/fence) -> COMPLETED.
    Expired claims without completion become UNCERTAIN.
    Shared authoritative state for multi-host workers when Redis is the backend.

    Legacy-key guard (tenant ids containing ``:`` or ``%``): before NT-10 the key used the unescaped
    tenant, which is ambiguous between tenant/key pairs. A row under that legacy key is never attributed.
    ``claim`` checks it atomically inside its script (no row is created while a legacy row exists). The
    readers (``get_status``, ``get_completed_result``, ``external_effect_may_have_started``) apply the same
    rule: when the current-key row is absent and a legacy row exists they raise
    ``IdempotencyOperationConflictError`` instead of answering "none", so another tenant's result is never
    returned and an absent answer is never given while a legacy row is unresolved.

    Limits: the reader check is two commands (read, then EXISTS), not one script; it is a fail-closed
    guard, not a transaction. It covers rolling deploys only in one direction: a not-yet-upgraded host
    still writes legacy keys, which upgraded hosts then see as ambiguous (fail closed, operator migrates
    or removes the row); an old host does not see rows written under the escaped key. The two-key
    claim script needs both keys in one hash slot, which a Redis Cluster cannot give (the legacy key is
    fixed by old hosts). No single-key variant keeps the guarantee: a pre-claim ``EXISTS`` or a
    post-claim check leaves a window in which an old host creates the legacy row and runs the effect
    while the new claim also succeeds, and re-keying new rows with a hash tag cannot co-locate them with
    the unchangeable legacy key. So for tenants whose escaped and legacy keys differ, a cluster client
    (or a ``CROSSSLOT`` rejection of the script) makes ``claim`` raise ``RedisClusterLegacyGuardError``
    before any row is written; tenants without ``:`` or ``%`` use a single-key script and work on a
    cluster. Hash fields are read as bytes or str keys (``decode_responses`` clients). Not exercised
    against a live Redis or Cluster.
    """

    @property
    def persistence_topology(self) -> PersistenceTopology:
        return PersistenceTopology.SHARED_MULTI_HOST

    def __init__(self, redis_client: Any) -> None:
        self._redis: Any = redis_client
        self._is_cluster_client: bool = any(c.__name__ == "RedisCluster" for c in type(redis_client).__mro__)

        self._claim_script = self._redis.register_script(
            """
            -- KEYS[1] = ledger key
            -- ARGV[1] = owner_id
            -- ARGV[2] = lease_expires_at (ISO)
            -- ARGV[3] = now (ISO)
            -- ARGV[4] = operation_tool_id
            -- ARGV[5] = operation_fingerprint
            --
            -- Returns array: {outcome_code, owner_id, lease_expires_at, fence, result_blob}
            -- outcome_code: acquired=1, replay=2, blocked=3, uncertain=4, conflict=5, schema=6,
            --               legacy-key row present=7

            local op_tool = ARGV[4]
            local op_fp = ARGV[5]

            local function identity_matches()
                local stored_tool = redis.call("HGET", KEYS[1], "operation_tool_id")
                local stored_fp = redis.call("HGET", KEYS[1], "operation_fingerprint")
                if (not stored_tool or stored_tool == "")
                    and (not stored_fp or stored_fp == "")
                    and op_tool == "" and op_fp == "" then
                    return true
                end
                if not stored_tool or not stored_fp or op_tool == "" or op_fp == "" then
                    return false
                end
                return stored_tool == op_tool and stored_fp == op_fp
            end

            local status = redis.call("HGET", KEYS[1], "status")
            if not status then
                -- KEYS[2] (optional) = legacy ledger key (pre tenant-escape encoding). A row there may belong
                -- to this tenant or, the old encoding being ambiguous, to another tenant/key pair: fail closed.
                if KEYS[2] and redis.call("EXISTS", KEYS[2]) == 1 then
                    return {"7", "", "", "", ""}
                end
                redis.call("HSET", KEYS[1],
                    "status", "started",
                    "owner_id", ARGV[1],
                    "lease_expires_at", ARGV[2],
                    "fence", "1",
                    "operation_tool_id", op_tool,
                    "operation_fingerprint", op_fp,
                    "external_effect_may_have_started", "0",
                    "schema_version", "tool_idempotency_ledger.v1")
                return {"1", ARGV[1], ARGV[2], "1", ""}
            end

            local schema_version = redis.call("HGET", KEYS[1], "schema_version")
            if not schema_version or schema_version ~= "tool_idempotency_ledger.v1" then
                return {"6", "", "", "", ""}
            end

            if status == "completed" then
                if not identity_matches() then
                    return {"5", "", "", "", ""}
                end
                local blob = redis.call("HGET", KEYS[1], "result_blob") or ""
                return {"2", "", "", "", blob}
            end

            if status == "uncertain" then
                return {"4", "", "", "", ""}
            end

            local owner_id = redis.call("HGET", KEYS[1], "owner_id")
            local lease_expires_at = redis.call("HGET", KEYS[1], "lease_expires_at")
            local fence = redis.call("HGET", KEYS[1], "fence")

            if lease_expires_at > ARGV[3] then
                if not identity_matches() then
                    return {"5", "", "", "", ""}
                end
                if owner_id == ARGV[1] then
                    return {"1", owner_id, lease_expires_at, fence, ""}
                end
                return {"3", owner_id, lease_expires_at, fence, ""}
            end

            redis.call("HSET", KEYS[1], "status", "uncertain")
            return {"4", owner_id, lease_expires_at, fence, ""}
            """
        )

        self._complete_with_claim_script = self._redis.register_script(
            """
            -- KEYS[1] = ledger key
            -- ARGV[1] = owner_id
            -- ARGV[2] = fence
            -- ARGV[3] = result_blob
            -- ARGV[4] = completed_ttl_seconds (optional)
            --
            -- Returns: 1 success, 0 missing, 2 stale/invalid, 3 unsupported schema

            if redis.call("EXISTS", KEYS[1]) == 0 then
                return 0
            end

            local schema_version = redis.call("HGET", KEYS[1], "schema_version")
            if not schema_version or schema_version ~= "tool_idempotency_ledger.v1" then
                return 3
            end

            local status = redis.call("HGET", KEYS[1], "status")
            if status ~= "started" then
                return 2
            end

            local owner_id = redis.call("HGET", KEYS[1], "owner_id")
            local fence = redis.call("HGET", KEYS[1], "fence")
            local lease_expires_at = redis.call("HGET", KEYS[1], "lease_expires_at")
            if owner_id ~= ARGV[1] or fence ~= ARGV[2] then
                return 2
            end
            if not lease_expires_at or lease_expires_at <= ARGV[5] then
                return 2
            end

            redis.call("HSET", KEYS[1], "status", "completed", "result_blob", ARGV[3])
            if ARGV[4] ~= "" then
                redis.call("EXPIRE", KEYS[1], tonumber(ARGV[4]))
            end
            return 1
            """
        )

        self._mark_uncertain_with_claim_script = self._redis.register_script(
            """
            -- KEYS[1] = ledger key
            -- ARGV[1] = owner_id
            -- ARGV[2] = fence
            --
            -- Returns: 1 success, 0 missing, 2 stale/invalid, 3 unsupported schema

            if redis.call("EXISTS", KEYS[1]) == 0 then
                return 0
            end

            local schema_version = redis.call("HGET", KEYS[1], "schema_version")
            if not schema_version or schema_version ~= "tool_idempotency_ledger.v1" then
                return 3
            end

            local status = redis.call("HGET", KEYS[1], "status")
            if status ~= "started" then
                return 2
            end

            local owner_id = redis.call("HGET", KEYS[1], "owner_id")
            local fence = redis.call("HGET", KEYS[1], "fence")
            local lease_expires_at = redis.call("HGET", KEYS[1], "lease_expires_at")
            if owner_id ~= ARGV[1] or fence ~= ARGV[2] then
                return 2
            end
            if not lease_expires_at or lease_expires_at <= ARGV[3] then
                return 2
            end

            redis.call("HSET", KEYS[1], "status", "uncertain")
            return 1
            """
        )

        self._renew_lease_with_claim_script = self._redis.register_script(
            """
            -- KEYS[1] = ledger key
            -- ARGV[1] = owner_id
            -- ARGV[2] = fence
            -- ARGV[3] = now (ISO)
            -- ARGV[4] = proposed lease_expires_at (ISO)
            --
            -- One atomic read-check-write; only the lease end can change, and never to an earlier one.
            -- Returns {code, lease_expires_at}: code 1 renewed, 0 missing, 2 stale/expired/settled,
            -- 3 unsupported schema.

            if redis.call("EXISTS", KEYS[1]) == 0 then
                return {0, ""}
            end

            local schema_version = redis.call("HGET", KEYS[1], "schema_version")
            if not schema_version or schema_version ~= "tool_idempotency_ledger.v1" then
                return {3, ""}
            end

            local status = redis.call("HGET", KEYS[1], "status")
            if status ~= "started" then
                return {2, ""}
            end

            local owner_id = redis.call("HGET", KEYS[1], "owner_id")
            local fence = redis.call("HGET", KEYS[1], "fence")
            local lease_expires_at = redis.call("HGET", KEYS[1], "lease_expires_at")
            if owner_id ~= ARGV[1] or fence ~= ARGV[2] then
                return {2, ""}
            end
            if not lease_expires_at or lease_expires_at <= ARGV[3] then
                return {2, ""}
            end

            if ARGV[4] > lease_expires_at then
                redis.call("HSET", KEYS[1], "lease_expires_at", ARGV[4])
                lease_expires_at = ARGV[4]
            end
            return {1, lease_expires_at}
            """
        )

        self._record_started_script = self._redis.register_script(
            """
            if redis.call("EXISTS", KEYS[1]) == 1 then
                return 0
            end
            redis.call("HSET", KEYS[1],
                "status", "started",
                "fence", "1",
                "schema_version", "tool_idempotency_ledger.v1")
            if ARGV[1] ~= "" then
                redis.call("EXPIRE", KEYS[1], tonumber(ARGV[1]))
            end
            return 1
            """
        )

        self._abandon_pre_effect_with_claim_script = self._redis.register_script(
            """
            if redis.call("EXISTS", KEYS[1]) == 0 then
                return 0
            end
            local schema_version = redis.call("HGET", KEYS[1], "schema_version")
            if not schema_version or schema_version ~= "tool_idempotency_ledger.v1" then
                return 3
            end
            local status = redis.call("HGET", KEYS[1], "status")
            if status ~= "started" then
                return 2
            end
            local owner_id = redis.call("HGET", KEYS[1], "owner_id")
            local fence = redis.call("HGET", KEYS[1], "fence")
            local lease_expires_at = redis.call("HGET", KEYS[1], "lease_expires_at")
            if owner_id ~= ARGV[1] or fence ~= ARGV[2] then
                return 2
            end
            if not lease_expires_at or lease_expires_at <= ARGV[3] then
                return 2
            end
            local admitted = redis.call("HGET", KEYS[1], "external_effect_may_have_started") or "0"
            if admitted ~= "0" then
                return 2
            end
            redis.call("DEL", KEYS[1])
            return 1
            """
        )

        self._admit_external_effect_script = self._redis.register_script(
            """
            if redis.call("EXISTS", KEYS[1]) == 0 then
                return 0
            end
            local schema_version = redis.call("HGET", KEYS[1], "schema_version")
            if not schema_version or schema_version ~= "tool_idempotency_ledger.v1" then
                return 3
            end
            local status = redis.call("HGET", KEYS[1], "status")
            if status ~= "started" then
                return 2
            end
            local owner_id = redis.call("HGET", KEYS[1], "owner_id")
            local fence = redis.call("HGET", KEYS[1], "fence")
            local lease_expires_at = redis.call("HGET", KEYS[1], "lease_expires_at")
            if owner_id ~= ARGV[1] or fence ~= ARGV[2] then
                return 2
            end
            if not lease_expires_at or lease_expires_at <= ARGV[3] then
                return 2
            end
            local admitted = redis.call("HGET", KEYS[1], "external_effect_may_have_started") or "0"
            if admitted ~= "0" then
                return 1
            end
            redis.call("HSET", KEYS[1], "external_effect_may_have_started", "1")
            return 1
            """
        )

        self._reconcile_abandoned_pre_effect_script = self._redis.register_script(
            """
            if redis.call("EXISTS", KEYS[1]) == 0 then
                return 0
            end
            local schema_version = redis.call("HGET", KEYS[1], "schema_version")
            if not schema_version or schema_version ~= "tool_idempotency_ledger.v1" then
                return 3
            end
            local status = redis.call("HGET", KEYS[1], "status")
            if status ~= "started" then
                return 0
            end
            local stored_tool = redis.call("HGET", KEYS[1], "operation_tool_id") or ""
            local stored_fp = redis.call("HGET", KEYS[1], "operation_fingerprint") or ""
            if stored_tool ~= ARGV[1] or stored_fp ~= ARGV[2] then
                return 2
            end
            if ARGV[3] == "" or ARGV[4] == "" then
                return 4
            end
            local admitted = redis.call("HGET", KEYS[1], "external_effect_may_have_started") or "0"
            if admitted ~= "0" then
                return 0
            end
            redis.call("DEL", KEYS[1])
            return 1
            """
        )

        self._reconcile_redrive_script = self._redis.register_script(
            """
            -- KEYS[1] = ledger key
            -- ARGV[1] = operation_tool_id
            -- ARGV[2] = operation_fingerprint
            -- ARGV[3] = now (ISO)
            --
            -- One atomic read-check-delete. Returns: 1 deleted, 0 nothing to do, 2 identity conflict,
            -- 3 unsupported schema, 4 STARTED row with a live lease (refused).
            if redis.call("EXISTS", KEYS[1]) == 0 then
                return 0
            end
            local schema_version = redis.call("HGET", KEYS[1], "schema_version")
            if not schema_version or schema_version ~= "tool_idempotency_ledger.v1" then
                return 3
            end
            local stored_tool = redis.call("HGET", KEYS[1], "operation_tool_id") or ""
            local stored_fp = redis.call("HGET", KEYS[1], "operation_fingerprint") or ""
            if stored_tool == "" or stored_fp == "" or stored_tool ~= ARGV[1] or stored_fp ~= ARGV[2] then
                return 2
            end
            local status = redis.call("HGET", KEYS[1], "status")
            if status == "uncertain" then
                redis.call("DEL", KEYS[1])
                return 1
            end
            if status ~= "started" then
                return 0
            end
            local admitted = redis.call("HGET", KEYS[1], "external_effect_may_have_started") or "0"
            if admitted == "0" then
                return 0
            end
            local lease_expires_at = redis.call("HGET", KEYS[1], "lease_expires_at")
            if lease_expires_at and lease_expires_at ~= "" and lease_expires_at > ARGV[3] then
                return 4
            end
            redis.call("DEL", KEYS[1])
            return 1
            """
        )

    @staticmethod
    def _legacy_ledger_key(tenant_id: str, key: str) -> str | None:
        """Pre-NT-10 key (unescaped tenant), or ``None`` when it equals the current key."""
        legacy = f"idempotency:{tenant_id}:{key}"
        return None if legacy == RedisIdempotencyStore._ledger_key(tenant_id, key) else legacy

    def _reject_if_legacy_row(self, tenant_id: str, key: str) -> None:
        """Fail closed when the current-key row is absent but an ambiguous legacy-key row exists."""
        legacy_key = self._legacy_ledger_key(tenant_id, key)
        if legacy_key is None:
            return
        if self._redis.exists(legacy_key):
            raise IdempotencyOperationConflictError(
                "A ledger row exists under the legacy (unescaped tenant) key for this tenant/key pair; "
                "it cannot be attributed safely. Migrate or remove it before retrying.",
            )

    @staticmethod
    def _ledger_key(tenant_id: str, key: str) -> str:
        # Escape only the tenant part ("%" first, then ":"), so the first ":" after the prefix always ends it
        # and the mapping stays injective. The key part is verbatim: keys with ":" or "%" (for example
        # "...:run:...:exec:...") keep their historical Redis key. Only tenant ids containing ":" or "%" get a
        # new key.
        tenant_part = escape_tenant_key_part(tenant_id)
        return f"idempotency:{tenant_part}:{key}"

    @staticmethod
    def _serialize_result(result: ToolExecutionResult[BaseModel]) -> str:
        blob: bytes = pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL)
        return base64.b64encode(blob).decode("utf-8")

    @staticmethod
    def _deserialize_result(blob: str) -> ToolExecutionResult[BaseModel]:
        try:
            return pickle.loads(base64.b64decode(blob.encode("utf-8")))
        except (  # what reading bytes of a gone or changed class can raise
            pickle.UnpicklingError,
            AttributeError,
            ImportError,
            EOFError,
            IndexError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            raise IdempotencyStoredRecordUnreadableError(f"Stored result cannot be read: {exc}") from exc

    def _decode(self, value: Any) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return str(value)

    @staticmethod
    def _field(data: dict[Any, Any], name: str) -> Any:
        """Hash field by bytes or str name (a ``decode_responses`` client returns str keys)."""
        raw = data.get(name.encode("utf-8"))
        if raw is None:
            raw = data.get(name)
        return raw

    def _require_ledger_schema_hash(self, data: dict[Any, Any]) -> None:
        if not data:
            return
        raw = self._field(data, "schema_version")
        schema_version = self._decode(raw) if raw is not None else None
        assert_tool_idempotency_ledger_schema_version(schema_version if schema_version else None)

    def _ledger_schema_version_from_key(self, ledger_key: str) -> str | None:
        raw = self._redis.hget(ledger_key, "schema_version")
        if raw is None:
            return None
        return self._decode(raw)

    def _raise_ledger_schema_for_key(self, ledger_key: str) -> None:
        assert_tool_idempotency_ledger_schema_version(self._ledger_schema_version_from_key(ledger_key))

    def _reject_stale_mutation_script_result(
        self,
        script_result: int,
        ledger_key: str,
        *,
        stale_message: str,
    ) -> None:
        if script_result == 3:
            self._raise_ledger_schema_for_key(ledger_key)
        if script_result != 1:
            raise StaleClaimError(stale_message)

    @staticmethod
    def _operation_args(
        operation_identity: InvocationOperationIdentity | None,
    ) -> tuple[str, str]:
        if operation_identity is None:
            return "", ""
        return (
            operation_identity.tool_id,
            operation_identity.operation_fingerprint,
        )

    def claim(
        self,
        tenant_id: str,
        key: str,
        owner_id: str,
        lease_seconds: int,
        operation_identity: InvocationOperationIdentity | None = None,
    ) -> ClaimResult:
        now = datetime.now(UTC)
        lease_expires_at = now + timedelta(seconds=lease_seconds)
        ledger_key = self._ledger_key(tenant_id, key)
        op_tool, op_fp = self._operation_args(operation_identity)
        legacy_key = self._legacy_ledger_key(tenant_id, key)
        if legacy_key is not None and self._is_cluster_client:
            raise RedisClusterLegacyGuardError(_CLUSTER_REFUSAL)
        try:
            raw = self._claim_script(
                keys=[ledger_key] if legacy_key is None else [ledger_key, legacy_key],
                args=[
                    owner_id,
                    lease_expires_at.isoformat(),
                    now.isoformat(),
                    op_tool,
                    op_fp,
                ],
            )
        except Exception as exc:
            if legacy_key is not None and "CROSSSLOT" in str(exc).upper():
                raise RedisClusterLegacyGuardError(_CLUSTER_REFUSAL) from exc
            raise
        outcome_code = self._decode(raw[0])
        if outcome_code == "1":
            claim = InvocationClaim(
                tenant_id=tenant_id,
                key=key,
                owner_id=self._decode(raw[1]),
                lease_expires_at=datetime.fromisoformat(self._decode(raw[2])),
                fence=int(self._decode(raw[3])),
                operation_identity=operation_identity,
            )
            return ClaimResult(outcome=ClaimOutcome.ACQUIRED, claim=claim)
        if outcome_code == "2":
            blob = self._decode(raw[4])
            if not blob:
                raise IdempotencyStoredRecordUnreadableError("Ledger corruption: COMPLETED without result_blob")
            return ClaimResult(
                outcome=ClaimOutcome.REPLAY_COMPLETED,
                completed_result=self._deserialize_result(blob),
            )
        if outcome_code == "3":
            return ClaimResult(outcome=ClaimOutcome.BLOCKED_ACTIVE)
        if outcome_code == "5":
            raise IdempotencyOperationConflictError(
                "Idempotency key is bound to a different logical operation.",
            )
        if outcome_code == "6":
            self._raise_ledger_schema_for_key(ledger_key)
        if outcome_code == "7":
            raise IdempotencyOperationConflictError(
                "A ledger row exists under the legacy (unescaped tenant) key for this tenant/key pair; "
                "it cannot be attributed safely. Migrate or remove it before retrying.",
            )
        return ClaimResult(outcome=ClaimOutcome.UNCERTAIN)

    def complete_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
        result: ToolExecutionResult[BaseModel],
        completed_ttl_seconds: int | None = None,
    ) -> None:
        ledger_key = self._ledger_key(tenant_id, key)
        serialized = self._serialize_result(result)
        ttl_arg = str(completed_ttl_seconds) if completed_ttl_seconds is not None else ""
        now_arg = datetime.now(UTC).isoformat()
        script_result = self._complete_with_claim_script(
            keys=[ledger_key],
            args=[claim.owner_id, str(claim.fence), serialized, ttl_arg, now_arg],
        )
        self._reject_stale_mutation_script_result(
            int(script_result),
            ledger_key,
            stale_message=(f"Stale completion rejected for key={key} fence={claim.fence}."),
        )

    def mark_uncertain_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
    ) -> None:
        ledger_key = self._ledger_key(tenant_id, key)
        now_arg = datetime.now(UTC).isoformat()
        script_result = self._mark_uncertain_with_claim_script(
            keys=[ledger_key],
            args=[claim.owner_id, str(claim.fence), now_arg],
        )
        self._reject_stale_mutation_script_result(
            int(script_result),
            ledger_key,
            stale_message=(f"Stale uncertain transition rejected for key={key} fence={claim.fence}."),
        )

    def renew_lease_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
        lease_seconds: int,
    ) -> InvocationClaim:
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        ledger_key = self._ledger_key(tenant_id, key)
        now = datetime.now(UTC)
        raw = self._renew_lease_with_claim_script(
            keys=[ledger_key],
            args=[
                claim.owner_id,
                str(claim.fence),
                now.isoformat(),
                (now + timedelta(seconds=lease_seconds)).isoformat(),
            ],
        )
        self._reject_stale_mutation_script_result(
            int(self._decode(raw[0])),
            ledger_key,
            stale_message=(f"Stale lease renewal rejected for key={key} fence={claim.fence}."),
        )
        return claim.model_copy(update={"lease_expires_at": datetime.fromisoformat(self._decode(raw[1]))})

    def abandon_pre_effect_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
    ) -> None:
        ledger_key = self._ledger_key(tenant_id, key)
        now_arg = datetime.now(UTC).isoformat()
        script_result = self._abandon_pre_effect_with_claim_script(
            keys=[ledger_key],
            args=[claim.owner_id, str(claim.fence), now_arg],
        )
        self._reject_stale_mutation_script_result(
            int(script_result),
            ledger_key,
            stale_message=(f"Stale pre-effect abandon rejected for key={key} fence={claim.fence}."),
        )

    def external_effect_may_have_started(
        self,
        tenant_id: str,
        key: str,
    ) -> bool:
        ledger_key = self._ledger_key(tenant_id, key)
        data = self._redis.hgetall(ledger_key)
        if not data:
            self._reject_if_legacy_row(tenant_id, key)
            return False
        self._require_ledger_schema_hash(data)
        raw = self._field(data, "external_effect_may_have_started")
        if raw is None:
            return False
        return self._decode(raw) == "1"

    def admit_external_effect_may_have_started_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
    ) -> None:
        ledger_key = self._ledger_key(tenant_id, key)
        now_arg = datetime.now(UTC).isoformat()
        script_result = self._admit_external_effect_script(
            keys=[ledger_key],
            args=[claim.owner_id, str(claim.fence), now_arg],
        )
        self._reject_stale_mutation_script_result(
            int(script_result),
            ledger_key,
            stale_message=(f"Stale effect admission rejected for key={key} fence={claim.fence}."),
        )

    def reconcile_abandoned_pre_effect_not_started(
        self,
        tenant_id: str,
        key: str,
        operation_identity: InvocationOperationIdentity,
        *,
        recovery_authority: PreEffectSuspendedWorkRecoveryAuthority,
    ) -> bool:
        validate_pre_effect_recovery_authority(recovery_authority)
        ledger_key = self._ledger_key(tenant_id, key)
        script_result = self._reconcile_abandoned_pre_effect_script(
            keys=[ledger_key],
            args=[
                operation_identity.tool_id,
                operation_identity.operation_fingerprint,
                recovery_authority.owner_id,
                str(recovery_authority.fence),
            ],
        )
        if script_result == 3:
            self._raise_ledger_schema_for_key(ledger_key)
        if script_result == 2:
            raise IdempotencyOperationConflictError(
                "Idempotency key is bound to a different logical operation.",
            )
        if script_result == 4:
            raise ValueError("recovery_authority correlation is required for pre-effect recovery.")
        return script_result == 1

    def reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
        self,
        tenant_id: str,
        key: str,
        operation_identity: InvocationOperationIdentity,
        *,
        recovery_authority: PreEffectSuspendedWorkRecoveryAuthority,
    ) -> bool:
        validate_pre_effect_recovery_authority(recovery_authority)
        ledger_key = self._ledger_key(tenant_id, key)
        script_result = int(
            self._reconcile_redrive_script(
                keys=[ledger_key],
                args=[
                    operation_identity.tool_id,
                    operation_identity.operation_fingerprint,
                    datetime.now(UTC).isoformat(),
                ],
            ),
        )
        if script_result == 3:
            self._raise_ledger_schema_for_key(ledger_key)
        if script_result == 2:
            raise IdempotencyOperationConflictError(
                "Idempotency key is bound to a different logical operation.",
            )
        return script_result == 1

    def record_started(
        self,
        tenant_id: str,
        key: str,
        lease_seconds: int | None = None,
    ) -> None:
        lease = lease_seconds if lease_seconds is not None else 300
        owner_id = f"legacy-{uuid4().hex}"
        outcome = self.claim(tenant_id, key, owner_id, lease)
        if outcome.outcome != ClaimOutcome.ACQUIRED:
            raise RuntimeError("Invocation already exists")

    def record_completed(
        self,
        tenant_id: str,
        key: str,
        result: ToolExecutionResult[BaseModel],
        completed_ttl_seconds: int | None = None,
    ) -> None:
        ledger_key = self._ledger_key(tenant_id, key)
        data = self._redis.hgetall(ledger_key)
        if not data:
            raise RuntimeError("Invalid state transition")
        self._require_ledger_schema_hash(data)
        owner_id = self._decode(self._field(data, "owner_id") or b"")
        lease_raw = self._field(data, "lease_expires_at")
        fence_raw = self._field(data, "fence") or b"1"
        if not owner_id or lease_raw is None:
            raise RuntimeError("Invalid state transition")
        status = self._decode(self._field(data, "status") or b"")
        if status != InvocationStatus.STARTED.value:
            raise RuntimeError("Invalid state transition")
        claim = InvocationClaim(
            tenant_id=tenant_id,
            key=key,
            owner_id=owner_id,
            lease_expires_at=datetime.fromisoformat(self._decode(lease_raw)),
            fence=int(self._decode(fence_raw)),
        )
        self.complete_with_claim(
            tenant_id,
            key,
            claim,
            result,
            completed_ttl_seconds=completed_ttl_seconds,
        )

    def get_status(
        self,
        tenant_id: str,
        key: str,
    ) -> InvocationStatus | None:
        ledger_key = self._ledger_key(tenant_id, key)
        data = self._redis.hgetall(ledger_key)
        if not data:
            self._reject_if_legacy_row(tenant_id, key)
            return None
        self._require_ledger_schema_hash(data)
        status = self._field(data, "status")
        if status is None:
            return None
        status_value = self._decode(status)
        try:
            return InvocationStatus(status_value)
        except ValueError:
            raise IdempotencyStoredRecordUnreadableError(f"Invalid ledger status value: {status_value}")

    def get_completed_result(
        self,
        tenant_id: str,
        key: str,
    ) -> ToolExecutionResult[BaseModel] | None:
        ledger_key = self._ledger_key(tenant_id, key)
        data = self._redis.hgetall(ledger_key)
        if not data:
            self._reject_if_legacy_row(tenant_id, key)
            return None
        self._require_ledger_schema_hash(data)
        status = self._field(data, "status")
        if status is None:
            return None
        if self._decode(status) != InvocationStatus.COMPLETED.value:
            return None
        blob = self._field(data, "result_blob")
        if blob is None:
            raise IdempotencyStoredRecordUnreadableError("Ledger corruption: COMPLETED without result_blob")
        return self._deserialize_result(self._decode(blob))
