# Residue and lint exemptions in the held delta f8085e40f4..4b391807e5 (AFS-W7-05-P212)

Enumeration only. Nothing was reverted and no held file was edited.

## Method and its limits

- Held delta: 321 paths (5 added, 35 deleted, 281 modified). The 11 paths of the OD-AF-65 appendix are left out.
- Part A1: for every other modified held `.py` file, `ruff check --fix` and `ruff format` were applied to the f8085e40f4 content. A hunk of the delta that is byte-equal to what these two produce is listed: it follows from the old file alone, so it repairs no named finding, and the commit gate (ruff check and ruff format check on whole staged files) forced it once the file was touched. This is mechanical and repeatable.
- Part A2: hunks that remove a violation `ruff` cannot fix by itself. These are candidates, not a verdict: such a hunk may also carry the finding's own change. They were not read one by one.
- Part A3: the reviewer's named items.
- NOT covered: (1) a hand-written change that repairs no finding and is not lint-driven cannot be found mechanically, and the 320-path delta was not read hunk by hunk for it; (2) a gate hunk that difflib merged with a neighbouring hand edit is not byte-equal and is missed by A1; (3) added and deleted files, and 6 modified non-Python files (documents, JSON, workflow), were not classified.
- Finding mapping: the pin delegate's `mapping_s5.txt` (not committed).

## Totals

- A1: 855 hunks in 123 files. The reviewer's named files are a small part of this.
- A2: 78 hunks in 37 files.

## A3. Items the reviewer named

| Path | What it is | Commit | Forced by the commit gate |
| --- | --- | --- | --- |
| `intergrax/runtime/notifications/deliveries/delivery_ledger.py` | 8 of 8 hunks are autofix or format output (annotations, `datetime.UTC`); see A1 | see A1 | yes, rules in A1 |
| `applications/lab_application/tests/host/test_lab_host_smoke.py` | 2 of 5 hunks are format only (see A1); the other 3 are the durable human decision store test of P192 (a finding repair) | 0f0d7a1ce7 (P192) | yes for the 2: ruff format |
| `intergrax/websearch/pipeline/search_and_read.py` | 16 of 18 hunks are autofix or format output (A1). The other 2 are behaviour: the `except Exception: continue` around the provider search is gone and the docstring says so; mapped to FRZ-CFG-01/02 (web search default), the reviewer calls it beyond the brief | c279941dd2 (P175) | no, for the 2 behaviour hunks |
| `intergrax/tools/providers/observability/bundle.py` | text only: metrics descriptions and tags lose PromQL and prometheus (finding A6, FRZ-CTR-02/06); log tool descriptions and tags lose Elasticsearch (the log search contract change, the part the reviewer calls beyond the brief) | 3d8ce94987 (metrics), b38523c687 (logs) | no, hand-written text |
| `testing_support/architecture/public_contract_boundary/policy.py` | one `if` condition reflowed onto one line. `testing_support/` is NOT a held path | 088c969ddf, then 52e9ce5ed3 touched the file | yes: ruff format |

## A1. Hunks equal to autofix or format output

`lines` are line numbers at 4b391807e5. `rules` are the ruff codes the old content reports on those lines; `format/autofix` means none is reported on the lines themselves (the file's codes are in the heading).

### `applications/lab_application/tests/host/test_lab_host_smoke.py`

Mapped to: FRZ-FRZ-08 composition-question-hitl-store-answer-false (13). Old file: ruff codes I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 18 | format/autofix | file:0f0d7a1ce7 | from intergrax.fastapi_core.config import ApiEnvironment | (nothing) |
| 25-25 | format/autofix | 0f0d7a1ce7 | client = TestClient( | client = TestClient(create_lab_application(settings=LabApplicationSett |

### `applications/legal_application/host/tool_wiring.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.modality.modality_profile (13). Old file: ruff codes I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 13-13 | format/autofix | 088c969ddf | (nothing) | (blank) |

### `applications/legal_application/serving/schemas.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.nexus.responses.response_schema (24). Old file: ruff codes I001, UP006, UP035, UP045; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 8-8 | UP035 | 088c969ddf | from typing import Any, Dict, List, Literal, Optional | from typing import Any, Literal |
| removed before 11 | format/autofix | file:088c969ddf | (blank) | (nothing) |
| 21-21 | UP006 | 088c969ddf | metadata: Dict[str, Any] = Field(default_factory=dict) | metadata: dict[str, Any] = Field(default_factory=dict) |
| 35-36 | UP045 | 088c969ddf | workspace_id: Optional[str] = None | workspace_id: str \| None = None |
| 41-41 | UP045 | 088c969ddf | user_id: Optional[str] = Field( | user_id: str \| None = Field( |
| 46-46 | UP045 | 088c969ddf | agent_id: Optional[str] = Field( | agent_id: str \| None = Field( |
| 50-53 | UP006, UP045 | 088c969ddf | attachments: List[AttachmentRefV1] = Field(default_factory=list) | attachments: list[AttachmentRefV1] = Field(default_factory=list) |
| 57-57 | UP045 | 088c969ddf | max_output_tokens: Optional[int] = None | max_output_tokens: int \| None = None |
| 69-69 | UP045 | 088c969ddf | run_id: Optional[str] = None | run_id: str \| None = None |
| 72-77 | UP006, UP045 | 088c969ddf | route: Dict[str, Any] | route: dict[str, Any] |

### `applications/local_workspace_application/workspaces/repository.py`

Mapped to: FRZ-DEBT-03 F2: name connected_source_ids draft aliases (3). Old file: ruff codes I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 12-20 | format/autofix | 088c969ddf | (nothing) | from intergrax.integrations.contracts.document_store import ( |
| removed before 91 | format/autofix | file:088c969ddf | from pydantic import BaseModel, ValidationError | (nothing) |
| 104-104 | format/autofix | 088c969ddf | _ENTITY_KNOWLEDGE_CONFIGURATION_CONNECTION_ATTACHMENT = ( | _ENTITY_KNOWLEDGE_CONFIGURATION_CONNECTION_ATTACHMENT = "knowledge_con |
| 112-112 | format/autofix | 088c969ddf | _ENTITY_CONNECTED_SOURCE_DELIVERY_SEQUENCE_ASSIGNMENT = ( | _ENTITY_CONNECTED_SOURCE_DELIVERY_SEQUENCE_ASSIGNMENT = "connected_sou |
| 126-126 | format/autofix | file:088c969ddf | (nothing) | (blank) |
| 235-235 | format/autofix | 088c969ddf | raise WorkspaceKnowledgeConfigurationRepositoryError( | raise WorkspaceKnowledgeConfigurationRepositoryError("knowledge_config |
| 278-278 | format/autofix | 088c969ddf | return [ | return [model_type.model_validate(dict(doc.data), strict=False) for do |
| 410-410 | format/autofix | 088c969ddf | row_key = ( | row_key = f"{receipt.workspace_id}:{receipt.source_id}:{receipt.delive |
| 422-423 | format/autofix | 088c969ddf | row_key = ( | row_key = f"{receipt.workspace_id}:{receipt.source_id}:{receipt.delive |
| 456-456 | format/autofix | 088c969ddf | ConnectedSourceDeliveryReceiptOwnershipIndexEntryV1.for_receipt( | ConnectedSourceDeliveryReceiptOwnershipIndexEntryV1.for_receipt(replac |
| 487-487 | format/autofix | 088c969ddf | partition_key = _partition( | partition_key = _partition(tenant_id, _ENTITY_CONNECTED_SOURCE_DELIVER |
| 515-515 | format/autofix | 088c969ddf | partition_key=_partition( | partition_key=_partition(head.tenant_id, _ENTITY_CONNECTED_SOURCE_DELI |
| 539-539 | format/autofix | 088c969ddf | partition_key=_partition( | partition_key=_partition(expected.tenant_id, _ENTITY_CONNECTED_SOURCE_ |
| 570-570 | format/autofix | 088c969ddf | assignment = ConnectedSourceDeliverySequenceAssignment.model_validate( | assignment = ConnectedSourceDeliverySequenceAssignment.model_validate( |
| 587-587 | format/autofix | 088c969ddf | partition_key=_partition( | partition_key=_partition(assignment.tenant_id, _ENTITY_CONNECTED_SOURC |
| 604-611 | format/autofix | 088c969ddf | prefix = self._delivery_sequence_head_key( | prefix = ( |
| 619-619 | format/autofix | 088c969ddf | assignment = ConnectedSourceDeliverySequenceAssignment.model_validate( | assignment = ConnectedSourceDeliverySequenceAssignment.model_validate( |
| 694-694 | format/autofix | 088c969ddf | if self.put_connected_source_delivery_sequence_assignment_if_absent( | if self.put_connected_source_delivery_sequence_assignment_if_absent(as |
| 723-723 | format/autofix | 088c969ddf | return ( | return f"{workspace_id}:{source_id}:{indexed_source_binding_id}:{deliv |
| 731-731 | format/autofix | 088c969ddf | partition_key=_partition( | partition_key=_partition(pointer.tenant_id, _ENTITY_MATERIALIZATION_AC |
| 766-775 | format/autofix | 088c969ddf | if ( | if expected.tenant_id != replacement.tenant_id or self._active_materia |
| 781-781 | format/autofix | 088c969ddf | partition_key=_partition( | partition_key=_partition(expected.tenant_id, _ENTITY_MATERIALIZATION_A |
| 798-798 | format/autofix | 088c969ddf | return ( | return f"{workspace_id}:{source_id}:{indexed_source_binding_id}:{remot |
| 848-849 | format/autofix | 088c969ddf | if parsed.ownership_scope != entry.ownership_scope or ( | if parsed.ownership_scope != entry.ownership_scope or (parsed.delivery |
| 860-860 | format/autofix | 088c969ddf | if ( | if retry is None or parse_delivery_receipt_ownership_index_entry(retry |
| 871-872 | format/autofix | 088c969ddf | if ( | if retry is None or parse_delivery_receipt_ownership_index_entry(retry |
| 886-886 | format/autofix | 088c969ddf | raise ConnectedSourceDeliveryReceiptOwnershipIndexError( | raise ConnectedSourceDeliveryReceiptOwnershipIndexError("delivery_rece |
| 939-939 | format/autofix | 088c969ddf | receipt = ConnectedSourceDeliveryReceipt.model_validate( | receipt = ConnectedSourceDeliveryReceipt.model_validate(dict(canonical |
| 949-949 | format/autofix | 088c969ddf | or receipt.knowledge_source_binding_ref | or receipt.knowledge_source_binding_ref != knowledge_source_binding_re |
| 973-973 | format/autofix | 088c969ddf | raise ConnectedSourceRecoveryMigrationGateError( | raise ConnectedSourceRecoveryMigrationGateError("migration_gate_confli |
| 976-976 | format/autofix | 088c969ddf | raise ConnectedSourceRecoveryMigrationGateError( | raise ConnectedSourceRecoveryMigrationGateError("migration_gate_store_ |
| 983-983 | format/autofix | 088c969ddf | raise ConnectedSourceRecoveryMigrationGateError( | raise ConnectedSourceRecoveryMigrationGateError("migration_gate_confli |
| 986-986 | format/autofix | 088c969ddf | raise ConnectedSourceRecoveryMigrationGateError( | raise ConnectedSourceRecoveryMigrationGateError("migration_gate_store_ |
| 990-990 | format/autofix | 088c969ddf | raise ConnectedSourceRecoveryMigrationGateError( | raise ConnectedSourceRecoveryMigrationGateError("migration_gate_confli |
| 1025-1025 | format/autofix | 088c969ddf | raise ConnectedSourceRecoveryMigrationGateError( | raise ConnectedSourceRecoveryMigrationGateError("migration_gate_identi |
| 1050-1050 | format/autofix | 088c969ddf | if ( | if stored is not None and stored.ownership_classification == "COMPLETE |
| 1096-1096 | format/autofix | 088c969ddf | items = [ | items = [ConnectedSourceOperationDeliveryAccounting.model_validate(dic |
| 1149-1149 | format/autofix | 088c969ddf | if ( | if stored is not None and stored.ownership_classification == "COMPLETE |
| 1180-1180 | format/autofix | 088c969ddf | complete_ownership = ( | complete_ownership = indexed_source_binding_id is not None and knowled |
| 1192-1192 | format/autofix | 088c969ddf | "COMPLETE_OWNERSHIP" | "COMPLETE_OWNERSHIP" if complete_ownership else "LEGACY_MIGRATION_REQU |
| 1198-1201 | format/autofix | 088c969ddf | if ( | if (indexed_source_binding_id is not None or knowledge_source_binding_ |
| 1238-1238 | format/autofix | 088c969ddf | matches = [ | matches = [item for item in versions if item.source_id == source_id] |
| 1366-1366 | format/autofix | 088c969ddf | if ( | if existing.tenant_id != operation.tenant_id or existing.workspace_id  |
| 1513-1513 | format/autofix | 088c969ddf | sort_timestamp != existing_sort_key[0] | sort_timestamp != existing_sort_key[0] and (sort_timestamp, sort_opera |
| 1648-1648 | format/autofix | 088c969ddf | and ref.materialization_ownership.ownership_mode | and ref.materialization_ownership.ownership_mode is KnowledgeMateriali |
| 1650-1650 | format/autofix | 088c969ddf | self.put_document_ownership_index_entry( | self.put_document_ownership_index_entry(WorkspaceDocumentOwnershipInde |
| 1666-1666 | format/autofix | 088c969ddf | and parsed.knowledge_source_binding_ref | and parsed.knowledge_source_binding_ref == entry.knowledge_source_bind |
| 1670-1670 | format/autofix | 088c969ddf | raise DocumentOwnershipIndexError( | raise DocumentOwnershipIndexError("document_ownership_index_conflict") |
| 1673-1673 | format/autofix | 088c969ddf | raise DocumentOwnershipIndexError( | raise DocumentOwnershipIndexError("document_ownership_index_store_unav |
| 1680-1680 | format/autofix | 088c969ddf | raise DocumentOwnershipIndexError( | raise DocumentOwnershipIndexError("document_ownership_index_conflict") |
| 1687-1687 | format/autofix | 088c969ddf | raise DocumentOwnershipIndexError( | raise DocumentOwnershipIndexError("document_ownership_index_conflict") |
| 1712-1712 | format/autofix | 088c969ddf | raise DocumentOwnershipIndexError( | raise DocumentOwnershipIndexError("document_ownership_index_delete_con |
| 1754-1755 | format/autofix | 088c969ddf | if any( | if any(getattr(entry, key) != value for key, value in scope.items()): |
| 1767-1767 | format/autofix | 088c969ddf | or ownership.ownership_mode | or ownership.ownership_mode is not KnowledgeMaterializationOwnershipMo |
| 1784-1784 | format/autofix | 088c969ddf | raise DocumentOwnershipIndexError( | raise DocumentOwnershipIndexError("document_ownership_index_reference_ |
| 1804-1805 | format/autofix | 088c969ddf | and parsed.indexed_source_binding_id | and parsed.indexed_source_binding_id == entry.indexed_source_binding_i |
| 1814-1814 | format/autofix | 088c969ddf | raise ConnectedSourceRecoveryOwnershipIndexError( | raise ConnectedSourceRecoveryOwnershipIndexError("recovery_ownership_i |
| 1818-1818 | format/autofix | 088c969ddf | raise ConnectedSourceRecoveryOwnershipIndexError( | raise ConnectedSourceRecoveryOwnershipIndexError("recovery_ownership_i |
| 1824-1825 | format/autofix | 088c969ddf | if ( | if retry is None or parse_recovery_ownership_index_entry(retry) != ent |
| 1828-1828 | format/autofix | 088c969ddf | raise ConnectedSourceRecoveryOwnershipIndexError( | raise ConnectedSourceRecoveryOwnershipIndexError("recovery_ownership_i |
| 1832-1832 | format/autofix | 088c969ddf | raise ConnectedSourceRecoveryOwnershipIndexError( | raise ConnectedSourceRecoveryOwnershipIndexError("recovery_ownership_i |
| 1853-1853 | format/autofix | 088c969ddf | raise ConnectedSourceRecoveryOwnershipIndexError( | raise ConnectedSourceRecoveryOwnershipIndexError("recovery_ownership_i |
| 1896-1896 | format/autofix | 088c969ddf | raise ConnectedSourceRecoveryOwnershipIndexError( | raise ConnectedSourceRecoveryOwnershipIndexError("recovery_ownership_i |
| 1905-1905 | format/autofix | 088c969ddf | raise ConnectedSourceRecoveryOwnershipIndexError( | raise ConnectedSourceRecoveryOwnershipIndexError("recovery_ownership_i |
| 1918-1918 | format/autofix | 088c969ddf | if ( | if canonical.partition_key != entry.canonical_partition_key or canonic |
| 1922-1922 | format/autofix | 088c969ddf | item = ConnectedSourceSyncEnqueueIntent.model_validate( | item = ConnectedSourceSyncEnqueueIntent.model_validate(dict(canonical. |
| 1940-1940 | format/autofix | 088c969ddf | item = ConnectedSourceOperationDeliveryAccounting.model_validate( | item = ConnectedSourceOperationDeliveryAccounting.model_validate(dict( |
| 1963-1963 | format/autofix | 088c969ddf | item = _WorkspaceDocumentIndexReceipt.model_validate( | item = _WorkspaceDocumentIndexReceipt.model_validate(dict(canonical.da |
| 1970-1970 | format/autofix | 088c969ddf | ownership.ownership_mode | ownership.ownership_mode is KnowledgeMaterializationOwnershipModeV1.CO |
| 2481-2481 | format/autofix | 088c969ddf | locators.append( | locators.append(ActiveKnowledgeIngestionLocator.model_validate(dict(do |
| 2510-2510 | format/autofix | 088c969ddf | raise WorkspaceKnowledgeConfigurationRepositoryError( | raise WorkspaceKnowledgeConfigurationRepositoryError("configuration_co |
| 2515-2515 | format/autofix | 088c969ddf | return store.put_if_absent( | return store.put_if_absent(_to_document_record(model, partition_key=pa |
| 2537-2537 | format/autofix | 088c969ddf | return store.delete_if_match( | return store.delete_if_match(expected=_to_document_record(model, parti |
| 2556-2556 | format/autofix | 088c969ddf | raise WorkspaceKnowledgeConfigurationRepositoryError( | raise WorkspaceKnowledgeConfigurationRepositoryError("knowledge_config |
| 2616-2616 | format/autofix | 088c969ddf | if ( | if expected.tenant_id != replacement.tenant_id or expected.workspace_i |
| 2713-2713 | format/autofix | 088c969ddf | raise WorkspaceKnowledgeConfigurationRepositoryError( | raise WorkspaceKnowledgeConfigurationRepositoryError("knowledge_config |
| 2759-2759 | format/autofix | 088c969ddf | raise WorkspaceKnowledgeConfigurationRepositoryError( | raise WorkspaceKnowledgeConfigurationRepositoryError("knowledge_config |
| 3042-3042 | format/autofix | 088c969ddf | raise WorkspaceKnowledgeConfigurationRepositoryError( | raise WorkspaceKnowledgeConfigurationRepositoryError("query_policy_sch |
| 3069-3069 | format/autofix | 088c969ddf | raise WorkspaceKnowledgeConfigurationRepositoryError( | raise WorkspaceKnowledgeConfigurationRepositoryError("knowledge_config |
| 3075-3075 | format/autofix | 088c969ddf | raise WorkspaceKnowledgeConfigurationRepositoryError( | raise WorkspaceKnowledgeConfigurationRepositoryError("query_policy_sch |

### `applications/local_workspace_application/workspaces/sync_service.py`

Mapped to: FRZ-DEBT-03 F2: name connected_source_ids draft aliases (3). Old file: ruff codes I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 11-13 | format/autofix | 088c969ddf | (nothing) | from local_workspace_application.workspaces.connected_source_sync_serv |
| removed before 19 | format/autofix | file:088c969ddf | ) | (nothing) |
| 121-121 | format/autofix | 088c969ddf | self._repository.put_source( | self._repository.put_source(source.model_copy(update={"status": Worksp |
| 133-133 | format/autofix | 088c969ddf | if ( | if (result.files_discovered > 0 and result.documents_indexed == 0 and  |
| 171-171 | format/autofix | 088c969ddf | self._repository.put_source( | self._repository.put_source(source.model_copy(update={"status": Worksp |

### `applications/research_application/host/wiring.py`

Mapped to: FRZ-DEBT-03 F2: name build_research_registry_for_host (1). Old file: ruff codes I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 9-9 | format/autofix | 088c969ddf | (nothing) | (blank) |

### `intergrax/agent_distribution/bounded_multi_agent_fanout.py`

Mapped to: FRZ-DEBT-03 F2: name FanOutExecutorContractError (2). Old file: ruff codes UP046, UP047; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 192-192 | format/autofix | 8d5b8a6c83 | ) -> tuple[FanOutItemOutcome[ResultT], ...]: | ) -> tuple[FanOutItemOutcome[ResultT], ...]: ... |

### `intergrax/applications/_shared/codecraft_wiring.py`

Mapped to: FRZ-DEBT-03 F2: module codecraft.profile (10). Old file: ruff codes I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 10-10 | format/autofix | file:088c969ddf | (nothing) | from intergrax.applications._shared.codegen_llm_resolver import resolv |

### `intergrax/applications/_shared/host_queue_execution_wiring.py`

Mapped to: FRZ-DEBT-03 F2: module integrations.core.binding (11). Old file: ruff codes I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 45-45 | format/autofix | 088c969ddf | Merge canonical platform queue-worker storage bindings when absent. | Merge canonical platform queue-worker storage bindings when absent. |
| 47-48 | format/autofix | 088c969ddf | Production deploys with ''include_queue_worker'' should bind Redis (id | Production deploys with ''include_queue_worker'' should bind Redis (id |
| 73-73 | format/autofix | 088c969ddf | "queue-enabled host requires integration_profile with platform " | "queue-enabled host requires integration_profile with platform key_val |
| 104-104 | format/autofix | 088c969ddf | "queue-enabled host requires platform key_value_cache provider exposin | "queue-enabled host requires platform key_value_cache provider exposin |

### `intergrax/applications/_shared/production_capacity_control_plane_policy_wiring.py`

Mapped to: FRZ-CTR-02/06 A5 capacity runtime names backends (7). Old file: ruff codes UP017; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 7-7 | format/autofix | 82a4bf5b95 | from datetime import datetime, timezone | from datetime import UTC, datetime |
| 30-30 | UP017 | 82a4bf5b95 | _POLICY_ISSUED_AT = datetime(2026, 8, 24, 0, 0, 0, tzinfo=timezone.utc | _POLICY_ISSUED_AT = datetime(2026, 8, 24, 0, 0, 0, tzinfo=UTC) |

### `intergrax/applications/_shared/task_defaults.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.task.task_metadata_keys (15). Old file: ruff codes F401, UP035, UP045; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 12-12 | UP035 | 088c969ddf | from typing import Callable, Optional | from collections.abc import Callable |
| 56-56 | UP045 | 088c969ddf | ) -> Optional[Callable[[Task], Task]]: | ) -> Callable[[Task], Task] \| None: |

### `intergrax/capability_catalog/__init__.py`

Mapped to: FRZ-DEBT-03 F2: name re-export CapabilityCatalogFederationCompleteness (7). Old file: ruff codes I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 12-15 | format/autofix | e0239fb82d | (nothing) | from intergrax.capability_catalog.default_text_search import ( |
| removed before 20 | format/autofix | file:e0239fb82d | ) | (nothing) |
| 38-44 | format/autofix | e0239fb82d | (nothing) | from intergrax.capability_catalog.governance import ( |
| removed before 54 | format/autofix | file:e0239fb82d | ) | (nothing) |

### `intergrax/capability_catalog/federation.py`

Mapped to: FRZ-DEBT-03 F2: name re-export CapabilityCatalogFederationCompleteness (7). Old file: ruff codes none; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 87-87 | format/autofix | e0239fb82d | federation_policy: CapabilityCatalogFederationPolicy = ( | federation_policy: CapabilityCatalogFederationPolicy = (CapabilityCata |
| 124-124 | format/autofix | e0239fb82d | source_ids=tuple( | source_ids=tuple(_source_id_sort_key(source.source_id) for source in o |

### `intergrax/capability_catalog/snapshot.py`

Mapped to: FRZ-DEBT-03 F2: name re-export CapabilityCatalogFederationCompleteness (7). Old file: ruff codes none; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 30-30 | format/autofix | e0239fb82d | schema_version: Literal["capability_catalog_snapshot.v1"] = ( | schema_version: Literal["capability_catalog_snapshot.v1"] = SCHEMA_CAP |
| 33-33 | format/autofix | e0239fb82d | federation_completeness: CapabilityCatalogFederationCompleteness = ( | federation_completeness: CapabilityCatalogFederationCompleteness = Cap |
| 48-48 | format/autofix | e0239fb82d | self.federation_completeness | self.federation_completeness == CapabilityCatalogFederationCompletenes |
| 53-53 | format/autofix | e0239fb82d | self.federation_completeness | self.federation_completeness == CapabilityCatalogFederationCompletenes |

### `intergrax/capability_catalog/snapshot_cache.py`

Mapped to: FRZ-DEBT-03 F2: name re-export CapabilityCatalogFederationCompleteness (7). Old file: ruff codes none; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 35-35 | format/autofix | e0239fb82d | IN_MEMORY_CAPABILITY_CATALOG_SNAPSHOT_CACHE_ID: Final = ( | IN_MEMORY_CAPABILITY_CATALOG_SNAPSHOT_CACHE_ID: Final = "capability_ca |
| 77-77 | format/autofix | e0239fb82d | self._entries: OrderedDict[CapabilityCatalogSnapshotCacheKey, Capabili | self._entries: OrderedDict[CapabilityCatalogSnapshotCacheKey, Capabili |
| 169-169 | format/autofix | e0239fb82d | federation_policy: CapabilityCatalogFederationPolicy = ( | federation_policy: CapabilityCatalogFederationPolicy = (CapabilityCata |
| 198-198 | format/autofix | e0239fb82d | if ( | if self._cache_failure_policy == CapabilityCatalogSnapshotCacheFailure |
| 216-216 | format/autofix | e0239fb82d | if ( | if self._cache_failure_policy == CapabilityCatalogSnapshotCacheFailure |
| 232-232 | format/autofix | e0239fb82d | if ( | if self._cache_failure_policy == CapabilityCatalogSnapshotCacheFailure |
| 252-252 | format/autofix | e0239fb82d | if ( | if self._cache_failure_policy == CapabilityCatalogSnapshotCacheFailure |

### `intergrax/context/assembly_runtime.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.context_lifecycle.message_sequence_execution_port (4). Old file: ruff codes I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 18-18 | format/autofix | 088c969ddf | (nothing) | from intergrax.runtime.context_lifecycle.repository import Optimizatio |

### `intergrax/debug/models.py`

Mapped to: FRZ-DEBT-03 F2: name re-export InteractionIntakeResponse (1). Old file: ruff codes UP006, UP035, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 8-8 | UP035 | 8d5b8a6c83 | from typing import Any, Dict, List, Optional | from typing import Any |
| 40-40 | UP006 | 8d5b8a6c83 | runs: List[RunSummaryItem] | runs: list[RunSummaryItem] |
| 45-47 | UP006, UP045 | 8d5b8a6c83 | cost: Optional[float] = None | cost: float \| None = None |
| 63-63 | UP045 | 8d5b8a6c83 | error: Optional[RunErrorResponse] = None | error: RunErrorResponse \| None = None |
| 91-91 | UP045 | 8d5b8a6c83 | def _coerce_optional_float(value: Any) -> Optional[float]: | def _coerce_optional_float(value: Any) -> float \| None: |
| 100-100 | UP045 | 8d5b8a6c83 | def _coerce_optional_int(value: Any) -> Optional[int]: | def _coerce_optional_int(value: Any) -> int \| None: |
| 112-113 | UP006, UP045 | 8d5b8a6c83 | trace_events: List[Dict[str, Any]] | trace_events: list[dict[str, Any]] |
| 119-119 | UP045 | 8d5b8a6c83 | agent_id: Optional[str] = None | agent_id: str \| None = None |
| 122-125 | UP006, UP045 | 8d5b8a6c83 | cost: Optional[float] = None | cost: float \| None = None |
| 150-151 | UP006, UP045 | 8d5b8a6c83 | last_error: Optional[str] = None | last_error: str \| None = None |
| 156-156 | UP006 | 8d5b8a6c83 | receipts: List[DeliveryReceiptItem] | receipts: list[DeliveryReceiptItem] |
| 161-161 | UP006 | 8d5b8a6c83 | experiments: List[Dict[str, Any]] | experiments: list[dict[str, Any]] |
| 174-174 | UP045 | 8d5b8a6c83 | tenant_id: Optional[str] = None | tenant_id: str \| None = None |
| 178-178 | UP006 | 8d5b8a6c83 | payload: Dict[str, Any] = Field(default_factory=dict) | payload: dict[str, Any] = Field(default_factory=dict) |
| 185-185 | UP006 | 8d5b8a6c83 | events: List[RuntimeEventItem] | events: list[RuntimeEventItem] |
| 195-195 | UP045 | 8d5b8a6c83 | notify_channel: Optional[str] = None | notify_channel: str \| None = None |
| 204-204 | UP006 | 8d5b8a6c83 | checkpoints: List[CheckpointItem] | checkpoints: list[CheckpointItem] |
| 212-215 | UP006, UP045 | 8d5b8a6c83 | uaep_step_index: Optional[int] = None | uaep_step_index: int \| None = None |
| 223-226 | UP045 | 8d5b8a6c83 | resume_token: Optional[str] = None | resume_token: str \| None = None |
| 230-231 | UP006, UP045 | 8d5b8a6c83 | partial_results: List[PartialResultItem] = Field(default_factory=list) | partial_results: list[PartialResultItem] = Field(default_factory=list) |
| 236-236 | UP045 | 8d5b8a6c83 | resume_token: Optional[str] = Field( | resume_token: str \| None = Field( |
| 240-240 | UP045 | 8d5b8a6c83 | user_id: Optional[str] = Field(default=None, description="Operator id  | user_id: str \| None = Field(default=None, description="Operator id fo |
| 245-245 | UP045 | 8d5b8a6c83 | run_id: Optional[str] = None | run_id: str \| None = None |
| 248-249 | UP045 | 8d5b8a6c83 | resume_token: Optional[str] = None | resume_token: str \| None = None |

### `intergrax/hosting/engine/health.py`

Mapped to: FRZ-DEBT-03 F2: name re-export hosting.engine.ports (3). Old file: ruff codes none; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 89-89 | format/autofix | 8d5b8a6c83 | raise HostedApplicationConfigurationError( | raise HostedApplicationConfigurationError("health_poll_interval_second |

### `intergrax/integrations/_shared/p2/clients.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, F401, F821, I001, UP035, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 7 | format/autofix | file:52e9ce5ed3,088c969ddf,0e423ed1ea | from intergrax.utils import attribute_access | (nothing) |
| 14-14 | F401 | 0e423ed1ea | from intergrax.integrations.contracts.browser_automation import Browse | from intergrax.integrations.contracts.browser_automation import PageCo |
| 27-32 | E501 | 0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | from intergrax.integrations.contracts.observability_backend import ( |
| 34-34 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.utils import attribute_access |
| 45-45 | UP045 | 0e423ed1ea | def get(self, partition_key: str, row_key: str) -> Optional[DocumentRe | def get(self, partition_key: str, row_key: str) -> DocumentRecord \| N |
| 75-75 | UP045 | 0e423ed1ea | row_key_prefix: Optional[str] = None, | row_key_prefix: str \| None = None, |
| 102-102 | UP045 | 0e423ed1ea | def get(self, tenant_id: str, key: str) -> Optional[bytes]: | def get(self, tenant_id: str, key: str) -> bytes \| None: |
| 113-113 | UP045 | 0e423ed1ea | ttl_seconds: Optional[int] = None, | ttl_seconds: int \| None = None, |
| 128-128 | UP045 | 0e423ed1ea | ttl_seconds: Optional[int] = None, | ttl_seconds: int \| None = None, |
| 152-152 | format/autofix | 0e423ed1ea | raise IntegrationConfigurationError( | raise IntegrationConfigurationError(f"SQL store is closed; create a ne |
| 174-174 | format/autofix | 0e423ed1ea | raise IntegrationConfigurationError( | raise IntegrationConfigurationError(f"SQL store is closed; create a ne |
| 235-235 | UP045 | 0e423ed1ea | def query_traces(self, *, limit: int = 20, name: Optional[str] = None) | def query_traces(self, *, limit: int = 20, name: str \| None = None) - |
| 455-455 | format/autofix | 0e423ed1ea | timeout_ms = ( | timeout_ms = int(navigation_timeout_s * 1000) if navigation_timeout_s  |

### `intergrax/integrations/_shared/p3/factories.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001, UP035, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 7 | format/autofix | file:0e423ed1ea | from intergrax.utils import attribute_access | (nothing) |
| 8-8 | format/autofix | 0e423ed1ea | (nothing) | from collections.abc import Callable |
| 10-10 | UP035 | 0e423ed1ea | from typing import Any, Callable, Optional | from typing import Any |
| 14-18 | E501 | 0e423ed1ea | from intergrax.integrations._shared.p2.configs import HttpIntegrationC | from intergrax.integrations._shared.p2.configs import ( |
| 58-58 | format/autofix | 0e423ed1ea | (blank) | from intergrax.utils import attribute_access |
| 65-67 | UP045 | 0e423ed1ea | search_provider: Optional[SearchProvider] = None, | search_provider: SearchProvider \| None = None, |
| 110-112 | UP045 | 0e423ed1ea | search_provider: Optional[SearchProvider] = None, | search_provider: SearchProvider \| None = None, |
| 153-155 | UP045 | 0e423ed1ea | vector_store: Optional[VectorStore] = None, | vector_store: VectorStore \| None = None, |
| 173-175 | UP045 | 0e423ed1ea | vector_store: Optional[VectorStore] = None, | vector_store: VectorStore \| None = None, |
| 189-191 | UP045 | 0e423ed1ea | vector_store: Optional[VectorStore] = None, | vector_store: VectorStore \| None = None, |
| 208-210 | UP045 | 0e423ed1ea | secrets_store: Optional[SecretsStore] = None, | secrets_store: SecretsStore \| None = None, |
| 223-223 | UP045 | 0e423ed1ea | def read_secret(self, mount: str, path: str, *, version: Optional[str] | def read_secret(self, mount: str, path: str, *, version: str \| None = |
| 255-257 | UP045 | 0e423ed1ea | observability_backend: Optional[ObservabilityBackend], | observability_backend: ObservabilityBackend \| None, |
| 277-279 | UP045 | 0e423ed1ea | observability_backend: Optional[ObservabilityBackend] = None, | observability_backend: ObservabilityBackend \| None = None, |
| 302-302 | UP045 | 0e423ed1ea | def query_traces(self, *, limit: int = 20, name: Optional[str] = None) | def query_traces(self, *, limit: int = 20, name: str \| None = None) - |
| 319-323 | E501 | 0e423ed1ea | metadata={k: v for k, v in item.items() if k not in {"id", "traceId",  | metadata={ |
| 347-349 | UP045 | 0e423ed1ea | observability_backend: Optional[ObservabilityBackend] = None, | observability_backend: ObservabilityBackend \| None = None, |
| 392-394 | UP045 | 0e423ed1ea | observability_backend: Optional[ObservabilityBackend] = None, | observability_backend: ObservabilityBackend \| None = None, |
| 448-450 | UP045 | 0e423ed1ea | observability_backend: Optional[ObservabilityBackend] = None, | observability_backend: ObservabilityBackend \| None = None, |
| 517-519 | UP045 | 0e423ed1ea | message_bus: Optional[MessageBus] = None, | message_bus: MessageBus \| None = None, |
| 535-537 | UP045 | 0e423ed1ea | message_bus: Optional[MessageBus] = None, | message_bus: MessageBus \| None = None, |
| 574-574 | UP045 | 0e423ed1ea | def get_message_result(self, message_id: str) -> Optional[bytes]: | def get_message_result(self, message_id: str) -> bytes \| None: |
| 596-596 | UP045 | 0e423ed1ea | def get_message_result(self, message_id: str) -> Optional[bytes]: | def get_message_result(self, message_id: str) -> bytes \| None: |
| 608-610 | UP045 | 0e423ed1ea | graph_store: Optional[GraphStore] = None, | graph_store: GraphStore \| None = None, |
| 626-626 | format/autofix | 0e423ed1ea | raise IntegrationConfigurationError( | raise IntegrationConfigurationError(f"Neo4j connection failed for {uri |
| 634-634 | format/autofix | 0e423ed1ea | (nothing) | (blank) |
| 641-641 | UP045 | 0e423ed1ea | def get_node(self, node_id: str) -> Optional[dict[str, Any]]: | def get_node(self, node_id: str) -> dict[str, Any] \| None: |
| 646-650 | E501 | 0e423ed1ea | return {"id": node_id, "labels": list(attribute_access.optional(node,  | return { |
| 671-673 | UP045 | 0e423ed1ea | relational_store: Optional[RelationalStore] = None, | relational_store: RelationalStore \| None = None, |
| 682-684 | UP045 | 0e423ed1ea | relational_store: Optional[RelationalStore] = None, | relational_store: RelationalStore \| None = None, |
| 692-694 | UP045 | 0e423ed1ea | implementation: Optional[RelationalStore], | implementation: RelationalStore \| None, |
| 717-719 | UP045 | 0e423ed1ea | object_storage: Optional[ObjectStorage] = None, | object_storage: ObjectStorage \| None = None, |
| 745-747 | UP045 | 0e423ed1ea | object_storage: Optional[ObjectStorage] = None, | object_storage: ObjectStorage \| None = None, |
| 766-768 | UP045 | 0e423ed1ea | notification_channel: Optional[NotificationChannel] = None, | notification_channel: NotificationChannel \| None = None, |
| 789-791 | UP045 | 0e423ed1ea | notification_channel: Optional[NotificationChannel] = None, | notification_channel: NotificationChannel \| None = None, |
| 817-819 | UP045 | 0e423ed1ea | browser_automation: Optional[BrowserAutomation] = None, | browser_automation: BrowserAutomation \| None = None, |
| 826-828 | E501 | 0e423ed1ea | HttpIntegrationConfig(base_url=config.base_url, api_key=config.api_key | HttpIntegrationConfig( |
| 852-854 | UP045 | 0e423ed1ea | browser_automation: Optional[BrowserAutomation] = None, | browser_automation: BrowserAutomation \| None = None, |

### `intergrax/integrations/_shared/p4/factories.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, F401, I001, UP035, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 7 | format/autofix | file:0e423ed1ea | from intergrax.utils import attribute_access | (nothing) |
| 8-9 | UP035 | 0e423ed1ea | from typing import Any, Callable, Optional | from collections.abc import Callable |
| removed before 11 | F401 | file:0e423ed1ea | from intergrax.integrations._shared.p2.clients import RestIssueTracker | (nothing) |
| 12-13 | F401 | 0e423ed1ea | from intergrax.integrations._shared.p2.factories import _open_httpx_cl | from intergrax.integrations._shared.p2.factories import _open_httpx_cl |
| removed before 15 | F401 | file:0e423ed1ea | from intergrax.integrations._shared.p4.configs import OpenSearchIntegr | (nothing) |
| 17-17 | F401 | 0e423ed1ea | from intergrax.integrations.contracts.vector_store import VectorStore | from intergrax.utils import attribute_access |
| 41-45 | E501 | 0e423ed1ea | metadata={k: v for k, v in item.items() if k not in {"id", "trace_id", | metadata={ |
| 57-57 | UP045 | 0e423ed1ea | traces_path: Optional[str] = None, | traces_path: str \| None = None, |
| 61-63 | UP045 | 0e423ed1ea | observability_backend: Optional[ObservabilityBackend] = None, | observability_backend: ObservabilityBackend \| None = None, |
| 90-90 | UP045 | 0e423ed1ea | def query_traces(self, *, limit: int = 20, name: Optional[str] = None) | def query_traces(self, *, limit: int = 20, name: str \| None = None) - |
| 186-188 | E501 | 0e423ed1ea | def _escalation_channel_factory(*, env_prefix: str, provider: str, def | def _escalation_channel_factory( |
| 191-193 | UP045 | 0e423ed1ea | notification_channel: Optional[NotificationChannel] = None, | notification_channel: NotificationChannel \| None = None, |

### `intergrax/integrations/_shared/p5/clients.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes F401, I001, UP035, UP045; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 7 | format/autofix | file:0e423ed1ea | from intergrax.utils import attribute_access | (nothing) |
| 9-10 | UP035 | 0e423ed1ea | from typing import Any, Callable, Mapping, Optional, Sequence | from collections.abc import Callable, Mapping, Sequence |
| 13-13 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations._shared.p3.clients import Neo4jGraphStore, |
| 15-17 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.ci_cd import CheckSuiteRecord, W |
| removed before 19 | F401 | file:0e423ed1ea | from intergrax.integrations.contracts.ci_cd import CheckSuiteRecord, C | (nothing) |
| removed before 26 | F401 | file:0e423ed1ea | from intergrax.integrations.contracts.secrets_store import SecretsStor | (nothing) |
| 28-28 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.utils import attribute_access |
| 50-50 | UP045 | 0e423ed1ea | def get_secret(self, path: str, *, version: Optional[str] = None) -> s | def get_secret(self, path: str, *, version: str \| None = None) -> str |
| 213-215 | UP045 | 0e423ed1ea | instant_fn: Optional[Callable[[str, Optional[float]], float]] = None, | instant_fn: Callable[[str, float \| None], float] \| None = None, |
| 252-252 | UP045 | 0e423ed1ea | def query_traces(self, *, limit: int = 20, name: Optional[str] = None) | def query_traces(self, *, limit: int = 20, name: str \| None = None) - |
| 314-314 | UP045 | 0e423ed1ea | parameters: Optional[Mapping[str, Any]] = None, | parameters: Mapping[str, Any] \| None = None, |
| 320-320 | UP045 | 0e423ed1ea | def get_node(self, node_id: str) -> Optional[GraphNodeRecord]: | def get_node(self, node_id: str) -> GraphNodeRecord \| None: |
| 357-357 | UP045 | 0e423ed1ea | def default_region(self) -> Optional[str]: | def default_region(self) -> str \| None: |
| 360-360 | UP045 | 0e423ed1ea | def resolve(self, category: str) -> Optional[str]: | def resolve(self, category: str) -> str \| None: |

### `intergrax/integrations/_shared/p5/factories.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, F401, F841, I001, UP035, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 7 | format/autofix | file:0e423ed1ea | from intergrax.utils import attribute_access | (nothing) |
| 8-9 | UP035 | 0e423ed1ea | from typing import Any, Callable, Optional | from collections.abc import Callable |
| 12-17 | E501, F401 | 0e423ed1ea | from intergrax.integrations._shared.p2.clients import RestIssueTracker | from intergrax.integrations._shared.p2.clients import RestIssueTracker |
| 20-20 | F401 | 0e423ed1ea | from intergrax.integrations._shared.p3.configs import MinioIntegration | from intergrax.integrations._shared.p3.configs import VectorIntegratio |
| removed before 32 | F401 | file:0e423ed1ea | OllamaInteractionAdapter, | (nothing) |
| removed before 40 | F401 | file:0e423ed1ea | from intergrax.integrations.contracts.interaction_surface import Inter | (nothing) |
| 49-49 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.utils import attribute_access |
| 57-59 | UP045 | 0e423ed1ea | relational_store: Optional[RelationalStore] = None, | relational_store: RelationalStore \| None = None, |
| 91-95 | UP045 | 0e423ed1ea | range_path: Optional[str] = None, | range_path: str \| None = None, |
| 138-138 | UP045 | 0e423ed1ea | def query_traces(self, *, limit: int = 20, name: Optional[str] = None) | def query_traces(self, *, limit: int = 20, name: str \| None = None) - |
| 162-164 | E501 | 0e423ed1ea | response = http.get(f"{traces_path}/{trace_id}" if traces_path else "/ | response = http.get( |
| 191-193 | UP045 | 0e423ed1ea | graph_store: Optional[GraphStore] = None, | graph_store: GraphStore \| None = None, |
| 203-205 | E501 | 0e423ed1ea | response = http.post("/db/neo4j/tx/commit", json={"statements": [{"sta | response = http.post( |
| 213-213 | UP045 | 0e423ed1ea | def get_node(self, node_id: str) -> Optional[dict[str, Any]]: | def get_node(self, node_id: str) -> dict[str, Any] \| None: |
| 235-237 | UP045 | 0e423ed1ea | issue_tracker: Optional[IssueTracker] = None, | issue_tracker: IssueTracker \| None = None, |
| 263-266 | E501, UP045 | 0e423ed1ea | def create_issue(self, *, title: str, description: str = "", labels: O | def create_issue(self, *, title: str, description: str = "", labels: l |
| 291-293 | UP045 | 0e423ed1ea | vector_store: Optional[VectorStore] = None, | vector_store: VectorStore \| None = None, |
| 313-315 | UP045 | 0e423ed1ea | relational_store: Optional[RelationalStore] = None, | relational_store: RelationalStore \| None = None, |
| 336-338 | UP045 | 0e423ed1ea | observability_backend: Optional[ObservabilityBackend] = None, | observability_backend: ObservabilityBackend \| None = None, |
| 356-358 | UP045 | 0e423ed1ea | relational_store: Optional[RelationalStore] = None, | relational_store: RelationalStore \| None = None, |
| 377-379 | UP045 | 0e423ed1ea | observability_backend: Optional[ObservabilityBackend] = None, | observability_backend: ObservabilityBackend \| None = None, |
| 397-399 | UP045 | 0e423ed1ea | observability_backend: Optional[ObservabilityBackend] = None, | observability_backend: ObservabilityBackend \| None = None, |
| 417-419 | UP045 | 0e423ed1ea | observability_backend: Optional[ObservabilityBackend] = None, | observability_backend: ObservabilityBackend \| None = None, |
| 443-445 | UP045 | 0e423ed1ea | secrets_store: Optional[SecretsStore] = None, | secrets_store: SecretsStore \| None = None, |
| 452-452 | UP045 | 0e423ed1ea | def read_secret(self, path: str, *, version: Optional[str] = None) ->  | def read_secret(self, path: str, *, version: str \| None = None) -> st |
| 474-476 | UP045 | 0e423ed1ea | secrets_store: Optional[SecretsStore] = None, | secrets_store: SecretsStore \| None = None, |
| 490-490 | UP045 | 0e423ed1ea | def read_secret(self, mount: str, path: str, *, version: Optional[str] | def read_secret(self, mount: str, path: str, *, version: str \| None = |
| 516-518 | UP045 | 0e423ed1ea | secrets_store: Optional[SecretsStore] = None, | secrets_store: SecretsStore \| None = None, |
| 534-536 | UP045 | 0e423ed1ea | secrets_store: Optional[SecretsStore] = None, | secrets_store: SecretsStore \| None = None, |
| 552-554 | UP045 | 0e423ed1ea | secrets_store: Optional[SecretsStore] = None, | secrets_store: SecretsStore \| None = None, |
| 563-563 | UP045 | 0e423ed1ea | def read_secret(self, path: str, *, version: Optional[str] = None) ->  | def read_secret(self, path: str, *, version: str \| None = None) -> st |
| 601-603 | UP045 | 0e423ed1ea | feature_flag: Optional[FeatureFlagBackend] = None, | feature_flag: FeatureFlagBackend \| None = None, |
| 647-649 | UP045 | 0e423ed1ea | feature_flag: Optional[FeatureFlagBackend] = None, | feature_flag: FeatureFlagBackend \| None = None, |
| 664-666 | UP045 | 0e423ed1ea | feature_flag: Optional[FeatureFlagBackend] = None, | feature_flag: FeatureFlagBackend \| None = None, |
| 681-683 | UP045 | 0e423ed1ea | ci_cd: Optional[CiCdBackend] = None, | ci_cd: CiCdBackend \| None = None, |
| 728-729 | UP045 | 0e423ed1ea | message_bus: Optional[MessageBus] = None, | message_bus: MessageBus \| None = None, |
| 747-749 | UP045 | 0e423ed1ea | object_storage: Optional[ObjectStorage] = None, | object_storage: ObjectStorage \| None = None, |
| 757-765 | E501 | 0e423ed1ea | access_key = str(config_overrides.get("access_key") or os.environ.get( | access_key = str( |
| 806-808 | UP045 | 0e423ed1ea | graph_store: Optional[GraphStore] = None, | graph_store: GraphStore \| None = None, |
| 824-826 | UP045 | 0e423ed1ea | graph_store: Optional[GraphStore] = None, | graph_store: GraphStore \| None = None, |
| 842-844 | UP045 | 0e423ed1ea | graph_store: Optional[GraphStore] = None, | graph_store: GraphStore \| None = None, |
| 860-862 | UP045 | 0e423ed1ea | graph_store: Optional[GraphStore] = None, | graph_store: GraphStore \| None = None, |
| 878-880 | UP045 | 0e423ed1ea | graph_store: Optional[GraphStore] = None, | graph_store: GraphStore \| None = None, |
| 898-898 | UP045 | 0e423ed1ea | def get_document(self, node_id: str) -> Optional[dict[str, Any]]: | def get_document(self, node_id: str) -> dict[str, Any] \| None: |
| 917-919 | UP045 | 0e423ed1ea | notification_channel: Optional[NotificationChannel] = None, | notification_channel: NotificationChannel \| None = None, |
| 928-934 | E501 | 0e423ed1ea | http.post("/v2/incidents", json={"name": attribute_access.optional(mes | http.post( |
| 941-943 | UP045 | 0e423ed1ea | cloud_platform: Optional[CloudPlatform] = None, | cloud_platform: CloudPlatform \| None = None, |
| 979-981 | UP045 | 0e423ed1ea | issue_tracker: Optional[IssueTracker] = None, | issue_tracker: IssueTracker \| None = None, |
| 997-999 | UP045 | 0e423ed1ea | issue_tracker: Optional[IssueTracker] = None, | issue_tracker: IssueTracker \| None = None, |
| 1015-1017 | UP045 | 0e423ed1ea | issue_tracker: Optional[IssueTracker] = None, | issue_tracker: IssueTracker \| None = None, |
| 1033-1035 | UP045 | 0e423ed1ea | notification_channel: Optional[NotificationChannel] = None, | notification_channel: NotificationChannel \| None = None, |
| 1060-1062 | UP045 | 0e423ed1ea | notification_channel: Optional[NotificationChannel] = None, | notification_channel: NotificationChannel \| None = None, |
| 1097-1099 | UP045 | 0e423ed1ea | observability_backend: Optional[ObservabilityBackend] = None, | observability_backend: ObservabilityBackend \| None = None, |
| 1117-1119 | UP045 | 0e423ed1ea | object_storage: Optional[ObjectStorage] = None, | object_storage: ObjectStorage \| None = None, |
| 1130-1132 | E501 | 0e423ed1ea | def put_object(self, *, bucket: str, key: str, body: bytes, content_ty | def put_object( |
| 1168-1170 | UP045 | 0e423ed1ea | model_serving_runtime: Optional[Any] = None, | model_serving_runtime: Any \| None = None, |

### `intergrax/integrations/_shared/p6/factories.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, F401, I001, UP035, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 8-9 | UP035 | 0e423ed1ea | from typing import Any, Callable, Optional | from collections.abc import Callable |
| 15-19 | E501 | 0e423ed1ea | from intergrax.integrations._shared.p5.clients import HttpCiCdBackend, | from intergrax.integrations._shared.p5.clients import ( |
| 24-24 | F401 | 0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Obs | from intergrax.integrations.contracts.observability_backend import Obs |
| 32-34 | UP045 | 0e423ed1ea | ci_cd: Optional[CiCdBackend] = None, | ci_cd: CiCdBackend \| None = None, |
| 115-117 | UP045 | 0e423ed1ea | ci_cd: Optional[CiCdBackend] = None, | ci_cd: CiCdBackend \| None = None, |
| 134-136 | UP045 | 0e423ed1ea | ci_cd: Optional[CiCdBackend] = None, | ci_cd: CiCdBackend \| None = None, |
| 153-155 | UP045 | 0e423ed1ea | ci_cd: Optional[CiCdBackend] = None, | ci_cd: CiCdBackend \| None = None, |
| 172-174 | UP045 | 0e423ed1ea | ci_cd: Optional[CiCdBackend] = None, | ci_cd: CiCdBackend \| None = None, |
| 191-193 | UP045 | 0e423ed1ea | notification_channel: Optional[NotificationChannel] = None, | notification_channel: NotificationChannel \| None = None, |
| 219-221 | UP045 | 0e423ed1ea | cloud_platform: Optional[CloudPlatform] = None, | cloud_platform: CloudPlatform \| None = None, |
| 247-249 | UP045 | 0e423ed1ea | notification_channel: Optional[NotificationChannel] = None, | notification_channel: NotificationChannel \| None = None, |
| 286-288 | UP045 | 0e423ed1ea | observability_backend: Optional[ObservabilityBackend] = None, | observability_backend: ObservabilityBackend \| None = None, |

### `intergrax/integrations/_shared/runtime_cutover_templates.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 23-23 | format/autofix | 0e423ed1ea | '    @property\n' | "    @property\n    def rag_store(self) -> VectorStore:\n        retur |
| 70-70 | format/autofix | 0e423ed1ea | "        content_type: str = \"application/octet-stream\",\n" | '        content_type: str = "application/octet-stream",\n' |
| 83-83 | format/autofix | 0e423ed1ea | "        method: PresignedUrlMethod = \"GET\",\n" | '        method: PresignedUrlMethod = "GET",\n' |
| 127-127 | format/autofix | 0e423ed1ea | "        step: str = \"15s\",\n" | '        step: str = "15s",\n' |
| 206-206 | format/autofix | 0e423ed1ea | "    def create_issue(self, *, title: str, body: str = \"\", labels: S | '    def create_issue(self, *, title: str, body: str = "", labels: Seq |
| 220-220 | format/autofix | 0e423ed1ea | "    def fetch_page(self, url: str, *, wait_until: str = \"load\") ->  | '    def fetch_page(self, url: str, *, wait_until: str = "load") -> Pa |

### `intergrax/integrations/contracts/observability_backend.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes UP035, UP045; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 8-9 | UP035 | 0e423ed1ea | from typing import Optional, Protocol, Sequence, runtime_checkable | from collections.abc import Sequence |
| 37-37 | UP045 | 0e423ed1ea | timestamp: Optional[str] = None | timestamp: str \| None = None |
| 111-111 | UP045 | 0e423ed1ea | name: Optional[str] = None, | name: str \| None = None, |

### `intergrax/integrations/contracts/search_provider.py`

Mapped to: FRZ-CTR-02/06 A1 web search binds concrete providers (3). Old file: ruff codes UP035; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 8-9 | UP035 | 257fecd19e | from typing import Protocol, Sequence, runtime_checkable | from collections.abc import Sequence |

### `intergrax/integrations/providers/document_parser/docling/adapter.py`

Mapped to: FRZ-CTR-02/06 A3 loaders import Docling provider (12). Old file: ruff codes F401, UP035; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 6-6 | UP035 | 8906dd31c8 | from typing import Sequence | from collections.abc import Sequence |

### `intergrax/integrations/providers/document_parser/docling/config.py`

Mapped to: FRZ-CTR-02/06 A3 loaders import Docling provider (12). Old file: ruff codes UP042; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 15-17 | format/autofix | 8906dd31c8 | server_url: str = Field( | server_url: str = Field(default_factory=lambda: os.getenv("INTERGRAX_D |
| 25-25 | format/autofix | 8906dd31c8 | raise RuntimeError( | raise RuntimeError(f"Invalid INTERGRAX_DOCLING_MODE='{raw}'. Allowed:  |

### `intergrax/integrations/providers/observability_backend/arize/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 33-33 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 109 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 111 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 139 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/braintrust/client.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes UP035, UP045; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 9-9 | UP035 | 0e423ed1ea | from typing import Mapping, Optional | from collections.abc import Mapping |
| 61-61 | UP045 | 0e423ed1ea | def query_traces(self, *, limit: int = 20, name: Optional[str] = None) | def query_traces(self, *, limit: int = 20, name: str \| None = None) - |
| 88-89 | UP045 | 0e423ed1ea | metadata: Optional[Mapping[str, object]] = None, | metadata: Mapping[str, object] \| None = None, |

### `intergrax/integrations/providers/observability_backend/braintrust/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001, UP035; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 8-9 | UP035 | 0e423ed1ea | from typing import Mapping, Protocol, runtime_checkable | from collections.abc import Mapping |
| 14-14 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 19 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| removed before 25 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 35-35 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| 67-69 | E501 | 0e423ed1ea | class BraintrustObservabilityIntegration(ObservabilityVendorIntegratio | class BraintrustObservabilityIntegration( |
| removed before 151 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 178 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/clickhouse/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 35-35 | format/autofix | 0e423ed1ea | (nothing) | (blank) |
| 50-52 | E501 | 0e423ed1ea | class ClickhouseObservabilityIntegration(ObservabilityVendorIntegratio | class ClickhouseObservabilityIntegration( |
| removed before 112 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 114 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 142 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/datadog/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 34-34 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 110 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 112 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 140 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/elasticsearch/client.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes UP035, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 9-9 | format/autofix | 0e423ed1ea | (nothing) | from collections.abc import Mapping |
| 11-11 | UP035 | 0e423ed1ea | from typing import Mapping, Optional, cast | from typing import cast |
| 158-158 | UP045 | 0e423ed1ea | def _parse_instant(payload: ProviderJsonMapping, *, eval_time: Optiona | def _parse_instant(payload: ProviderJsonMapping, *, eval_time: float \ |
| 207-207 | format/autofix | 0e423ed1ea | raise IntegrationConfigurationError( | raise IntegrationConfigurationError("Elasticsearch base_url is require |
| 307-307 | UP045 | 0e423ed1ea | def _index_path(self, index: Optional[str] = None) -> str: | def _index_path(self, index: str \| None = None) -> str: |
| 316-316 | UP045 | 0e423ed1ea | doc_id: Optional[str] = None, | doc_id: str \| None = None, |

### `intergrax/integrations/providers/observability_backend/elasticsearch/config.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes none; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 45-45 | format/autofix | 0e423ed1ea | if ( | if self.initial_backoff_seconds > 0 and self.max_backoff_seconds < sel |

### `intergrax/integrations/providers/observability_backend/elasticsearch/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:b38523c687,0e423ed1ea | (blank) | (nothing) |
| removed before 24 | format/autofix | file:b38523c687,0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 43-43 | format/autofix | 0e423ed1ea | (nothing) | (blank) |
| 58-60 | E501 | 0e423ed1ea | class ElasticsearchObservabilityIntegration(ObservabilityVendorIntegra | class ElasticsearchObservabilityIntegration( |
| removed before 162 | format/autofix | file:b38523c687,0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/grafana/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 34-34 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 110 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 112 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 140 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/helicone/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 33-33 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 109 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 111 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 139 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/honeycomb/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 35-35 | format/autofix | 0e423ed1ea | (nothing) | (blank) |
| 50-52 | E501 | 0e423ed1ea | class HoneycombObservabilityIntegration(ObservabilityVendorIntegration | class HoneycombObservabilityIntegration( |
| removed before 112 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 114 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 142 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/influxdb/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 34-34 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 110 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 112 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 140 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/langfuse/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 33-33 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 109 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 111 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 139 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/langsmith/client.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 9 | format/autofix | file:0e423ed1ea | from typing import Optional | (nothing) |
| 41-43 | E501 | 0e423ed1ea | metadata={k: v for k, v in item.items() if k not in {"id", "trace_id", | metadata={ |
| 79-81 | E501 | 0e423ed1ea | series=[MetricSeries(metric={"provider": "langsmith"}, points=[MetricP | series=[ |
| 96-96 | UP045 | 0e423ed1ea | def query_traces(self, *, limit: int = 20, name: Optional[str] = None) | def query_traces(self, *, limit: int = 20, name: str \| None = None) - |

### `intergrax/integrations/providers/observability_backend/langsmith/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 34-34 | format/autofix | 0e423ed1ea | (nothing) | (blank) |
| 49-51 | E501 | 0e423ed1ea | class LangsmithObservabilityIntegration(ObservabilityVendorIntegration | class LangsmithObservabilityIntegration( |
| removed before 145 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/loki/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 34-34 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 110 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 112 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 140 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/mlflow/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 34-34 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 110 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 112 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 140 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/newrelic/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 34-34 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 110 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 112 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 140 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/opensearch/client.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, UP035, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 9-9 | UP035 | 0e423ed1ea | from typing import Mapping, Optional | from collections.abc import Mapping |
| 42-42 | UP045 | 0e423ed1ea | def _index_path(self, index: Optional[str] = None) -> str: | def _index_path(self, index: str \| None = None) -> str: |
| 63-67 | E501 | 0e423ed1ea | series=[MetricSeries(metric={"provider": "opensearch"}, points=[Metric | series=[ |
| 124-124 | UP045 | 0e423ed1ea | def index_document(self, *, index: str, document: Mapping[str, object] | def index_document(self, *, index: str, document: Mapping[str, object] |

### `intergrax/integrations/providers/observability_backend/opensearch/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001, UP035; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 8-9 | UP035 | 0e423ed1ea | from typing import Mapping, Protocol, runtime_checkable | from collections.abc import Mapping |
| removed before 25 | format/autofix | file:b38523c687,0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| removed before 31 | format/autofix | file:b38523c687,0e423ed1ea | (blank) | (nothing) |
| 42-42 | format/autofix | file:b38523c687,0e423ed1ea | (nothing) | (blank) |
| 77-79 | E501 | 0e423ed1ea | class OpensearchObservabilityIntegration(ObservabilityVendorIntegratio | class OpensearchObservabilityIntegration( |
| removed before 176 | format/autofix | file:b38523c687,0e423ed1ea | (blank) | (nothing) |
| removed before 203 | format/autofix | file:b38523c687,0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/opentelemetry_collector/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 13-13 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 18 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| removed before 24 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 36-36 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| 52-54 | E501 | 0e423ed1ea | class OpenTelemetryCollectorObservabilityIntegration(ObservabilityVend | class OpenTelemetryCollectorObservabilityIntegration( |
| 62-64 | E501 | 0e423ed1ea | config: OpenTelemetryCollectorObservabilityIntegrationConfig = OpenTel | config: OpenTelemetryCollectorObservabilityIntegrationConfig = ( |
| removed before 135 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 162 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/otel/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 34-34 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 110 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 112 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 140 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/phoenix/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 33-33 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 109 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 111 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 139 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/posthog/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 34-34 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 110 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 112 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 140 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/prometheus/client.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes UP035, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 8-8 | UP035 | 0e423ed1ea | from typing import Optional, Sequence | from collections.abc import Sequence |
| 84-84 | format/autofix | 0e423ed1ea | raise IntegrationConfigurationError( | raise IntegrationConfigurationError("Prometheus base_url is required ( |
| 129-129 | UP045 | 0e423ed1ea | def query_traces(self, *, limit: int = 20, name: Optional[str] = None) | def query_traces(self, *, limit: int = 20, name: str \| None = None) - |

### `intergrax/integrations/providers/observability_backend/prometheus/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 13-13 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 18 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 35-35 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| 60-62 | E501 | 0e423ed1ea | class PrometheusObservabilityIntegration(ObservabilityVendorIntegratio | class PrometheusObservabilityIntegration( |
| removed before 140 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 167 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/sentry/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 13-13 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 18 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| removed before 24 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 37-37 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 134 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 161 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/signoz/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 34-34 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 110 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 112 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 140 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/splunk/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 34-34 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 110 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 112 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 140 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/tempo/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 34-34 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 110 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 112 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 140 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/observability_backend/wandb/integration.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| 12-12 | format/autofix | 0e423ed1ea | (nothing) | from intergrax.integrations.contracts.observability_backend import Met |
| removed before 17 | format/autofix | file:0e423ed1ea | from intergrax.integrations.contracts.observability_backend import Met | (nothing) |
| 33-33 | format/autofix | file:0e423ed1ea | (nothing) | (blank) |
| removed before 109 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 111 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |
| removed before 139 | format/autofix | file:0e423ed1ea | (blank) | (nothing) |

### `intergrax/integrations/providers/relational_store/sqlite/register.py`

Mapped to: FRZ-DEBT-03 F2: module integrations.registry.catalog_manifests (9). Old file: ruff codes I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 12 | format/autofix | file:088c969ddf | from intergrax.integrations.providers.relational_store.sqlite.contract | (nothing) |

### `intergrax/integrations/providers/sandbox_host/e2b/network_policy.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.sandbox.network_egress (4). Old file: ruff codes I001, UP035; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 10-10 | format/autofix | 088c969ddf | (nothing) | from collections.abc import Mapping, Sequence |
| removed before 12 | UP035 | file:088c969ddf | from typing import Mapping, Sequence | (nothing) |
| 56-56 | format/autofix | 088c969ddf | "E2B domain filtering is enforced on TLS:443 only; " | f"E2B domain filtering is enforced on TLS:443 only; unsupported port:  |

### `intergrax/integrations/providers/search_provider/bing/__init__.py`

Mapped to: FRZ-DEBT-03 F2: module websearch.providers.bing_provider (3). Old file: ruff codes F401, F821, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 11 | I001 | file:86fa92ccf7,088c969ddf | from intergrax.utils.lazy_export import export_from_bundle | (nothing) |
| 17-17 | format/autofix | 088c969ddf | (nothing) | from intergrax.utils.lazy_export import export_from_bundle |
| 54-54 | format/autofix | 088c969ddf | (nothing) | (blank) |

### `intergrax/integrations/providers/search_provider/bing/adapter.py`

Mapped to: FRZ-DEBT-03 F2: module websearch.providers.bing_provider (3). Old file: ruff codes UP035; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 8-8 | UP035 | 088c969ddf | from typing import Sequence | from collections.abc import Sequence |

### `intergrax/integrations/providers/search_provider/google_cse/__init__.py`

Mapped to: FRZ-DEBT-03 F2: module websearch.providers.google_cse_provider (3). Old file: ruff codes F401, F821, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 11 | I001 | file:86fa92ccf7,088c969ddf | from intergrax.utils.lazy_export import export_from_bundle | (nothing) |
| 19-19 | format/autofix | 088c969ddf | (nothing) | from intergrax.utils.lazy_export import export_from_bundle |
| 58-58 | format/autofix | 088c969ddf | (nothing) | (blank) |

### `intergrax/integrations/providers/search_provider/google_cse/adapter.py`

Mapped to: FRZ-DEBT-03 F2: module websearch.providers.google_cse_provider (3). Old file: ruff codes UP035; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 8-8 | UP035 | 088c969ddf | from typing import Sequence | from collections.abc import Sequence |

### `intergrax/integrations/providers/vector_store/pinecone/config.py`

Mapped to: FRZ-DEBT-03 F2: module rag.vectorstore.providers.pinecone_vector_store (2). Old file: ruff codes UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 9-9 | format/autofix | 088c969ddf | from typing import Literal, Optional | from typing import Literal |
| 45-46 | UP045 | 088c969ddf | cloud: Optional[str] = None | cloud: str \| None = None |
| 86-86 | format/autofix | 088c969ddf | collection_name = ( | collection_name = os.environ.get(ENV_PINECONE_COLLECTION, DEFAULT_COLL |

### `intergrax/integrations/registry/__init__.py`

Mapped to: FRZ-DEBT-03 F2: module integrations.core.defaults (3). Old file: ruff codes I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 12-15 | format/autofix | 088c969ddf | (nothing) | from intergrax.integrations.registry.bootstrap import ( |
| removed before 26 | format/autofix | file:088c969ddf | from intergrax.integrations.registry.plugin_register import ( | (nothing) |
| 32-35 | format/autofix | 088c969ddf | (nothing) | ) |

### `intergrax/integrations/registry/contract_spec.py`

Mapped to: FRZ-DEBT-03 F2: module integrations.registry.runtime_binding (2). Old file: ruff codes F401, F811; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 9 | F401 | file:86fa92ccf7,8d5b8a6c83,088c969ddf | from dataclasses import dataclass, field | (nothing) |
| 10-10 | F401 | 088c969ddf | from types import MappingProxyType | from typing import TYPE_CHECKING |
| 91-91 | format/autofix | 088c969ddf | (nothing) | (blank) |
| 148-148 | format/autofix | 088c969ddf | PlatformIntegrationCapability.HEALTH_CHECK.value in capability_values | PlatformIntegrationCapability.HEALTH_CHECK.value in capability_values  |
| 193-193 | format/autofix | 088c969ddf | msg = ( | msg = f"Integration {slug!r}: duplicate contract spec category {spec.c |
| 217-217 | format/autofix | 088c969ddf | msg = ( | msg = f"Integration {slug!r} is missing explicit contract_specs for ty |
| 239-239 | format/autofix | 088c969ddf | f"Integration contract identity mismatch for slug {normalized_slug!r}: | f"Integration contract identity mismatch for slug {normalized_slug!r}: |

### `intergrax/integrations/registry/factory.py`

Mapped to: FRZ-DEBT-03 F2: module integrations.core.binding (11). Old file: ruff codes F401, I001, UP035, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 8-9 | UP035 | 088c969ddf | from typing import Any, Mapping, Optional | from collections.abc import Mapping |
| removed before 12 | format/autofix | file:088c969ddf | from intergrax.runtime.integrations.contract_metadata import CategoryI | (nothing) |
| removed before 16 | F401 | file:088c969ddf | UnknownIntegrationCategoryError, | (nothing) |
| 18-18 | format/autofix | file:088c969ddf | (nothing) | from intergrax.integrations.core.slug import SlugInput, coerce_slug |
| 20-22 | F401 | 088c969ddf | from intergrax.integrations.registry.profile import IntegrationProfile | from intergrax.integrations.registry.profile import IntegrationProfile |
| 34-34 | UP045 | 088c969ddf | defaults: Optional[IntegrationProfile] = None, | defaults: IntegrationProfile \| None = None, |
| 61-61 | UP045 | 088c969ddf | profile: Optional[IntegrationProfile] = None, | profile: IntegrationProfile \| None = None, |
| 82-82 | format/autofix | 088c969ddf | raise IntegrationConfigurationError( | raise IntegrationConfigurationError(f"No integration slug configured f |
| 130-131 | UP045 | 088c969ddf | profile: Optional[IntegrationProfile] = None, | profile: IntegrationProfile \| None = None, |
| 171-171 | UP045 | 088c969ddf | config: Optional[Mapping[str, Any]] = None, | config: Mapping[str, Any] \| None = None, |

### `intergrax/integrations/registry/presets.py`

Mapped to: FRZ-DEBT-03 F2: module integrations.registry.catalog_manifests (9). Old file: ruff codes F401, I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 10 | F401 | file:088c969ddf | DOPPLER, | (nothing) |
| removed before 30 | F401 | file:088c969ddf | VAULT, | (nothing) |

### `intergrax/llm_adapters/_shared/openai_tool_call_interop.py`

Mapped to: FRZ-DEBT-03 F2: name llm_tool_call_from_openai_shape (1). Old file: ruff codes F401; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 7 | F401 | file:8d5b8a6c83 | import json | (nothing) |
| 29-29 | format/autofix | 8d5b8a6c83 | tc_id = attribute_access.optional(tc, "id", None) or ( | tc_id = attribute_access.optional(tc, "id", None) or (tc.get("id") if  |

### `intergrax/marketplace/__init__.py`

Mapped to: FRZ-DEBT-03 F2: name hard_marketplace_tenant_isolation (2). Old file: ruff codes I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 8-8 | format/autofix | 9d0e184a1d | (nothing) | from intergrax.marketplace.discovery import MarketplaceDiscoveryServic |
| 25-25 | format/autofix | file:9d0e184a1d | (nothing) | from intergrax.marketplace.recommendation import MarketplaceRecommenda |
| removed before 27 | format/autofix | file:9d0e184a1d | from intergrax.marketplace.discovery import MarketplaceDiscoveryServic | (nothing) |
| removed before 32 | format/autofix | file:9d0e184a1d | from intergrax.marketplace.visibility import ( | (nothing) |

### `intergrax/marketplace/acquisition/service.py`

Mapped to: FRZ-DEBT-03 F2: name re-export CapabilityCatalogFederationCompleteness (7). Old file: ruff codes I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 9-9 | format/autofix | e0239fb82d | (nothing) | (blank) |
| 133-133 | format/autofix | e0239fb82d | observer_failure_policy: MarketplaceObserverFailurePolicy = ( | observer_failure_policy: MarketplaceObserverFailurePolicy = Marketplac |
| 172-174 | format/autofix | e0239fb82d | discovery_correlation_id, query_correlation_id = ( | discovery_correlation_id, query_correlation_id = resolve_acquisition_d |
| 197-197 | format/autofix | e0239fb82d | tuple( | tuple(_to_machine_recommendation(item) for item in pipeline.recommenda |
| 204-204 | format/autofix | e0239fb82d | completeness = _federation_completeness( | completeness = _federation_completeness(pipeline.catalog_federation_co |
| 225-225 | format/autofix | e0239fb82d | if ( | if selection.discovery_correlation_id != acquire_response.discovery_co |
| 229-229 | format/autofix | e0239fb82d | if ( | if acquire_response.outcome is not MachineCapabilityAcquisitionOutcome |
| 233-233 | format/autofix | e0239fb82d | recommended_keys = { | recommended_keys = {item.release.release_sort_key for item in acquire_ |
| 247-259 | format/autofix | e0239fb82d | delivery = ( | delivery = self.handoff_orchestrator.deliver_explicit_selection_from_p |

### `intergrax/marketplace/observed_pipeline.py`

Mapped to: FRZ-DEBT-03 F2: name re-export CapabilityCatalogFederationCompleteness (7). Old file: ruff codes none; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 89-89 | format/autofix | e0239fb82d | MarketplaceDiagnosticOutcome.EMPTY | MarketplaceDiagnosticOutcome.EMPTY if not listing_views else Marketpla |
| 129-129 | format/autofix | e0239fb82d | MarketplaceDiagnosticOutcome.EMPTY | MarketplaceDiagnosticOutcome.EMPTY if not governed.allowed else Market |

### `intergrax/marketplace/service.py`

Mapped to: FRZ-DEBT-03 F2: name re-export CapabilityCatalogFederationCompleteness (7). Old file: ruff codes I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 16 | format/autofix | file:e0239fb82d | from intergrax.capability_catalog.snapshot import CapabilityCatalogSna | (nothing) |
| removed before 30 | format/autofix | file:e0239fb82d | from intergrax.marketplace.errors import MarketplaceCatalogConfigurati | (nothing) |
| 36-38 | format/autofix | e0239fb82d | (nothing) | from intergrax.contracts.marketplace.metadata_source import Marketplac |
| 41-47 | format/autofix | e0239fb82d | from intergrax.capability_catalog.snapshot import CapabilityCatalogFed | from intergrax.marketplace.errors import MarketplaceCatalogConfigurati |
| 84-85 | format/autofix | e0239fb82d | self._listing_text_search = ( | self._listing_text_search = listing_text_search or DefaultMarketplaceL |
| 175-175 | format/autofix | e0239fb82d | MarketplaceDiagnosticOutcome.EMPTY | MarketplaceDiagnosticOutcome.EMPTY if not searched else MarketplaceDia |
| 231-231 | format/autofix | e0239fb82d | "marketplace catalog source must be present in federated catalog: " | f"marketplace catalog source must be present in federated catalog: {so |

### `intergrax/memory/provider_qualification/bindings.py`

Mapped to: FRZ-DEBT-03 F2: module memory.user_profile_store (14). Old file: ruff codes none; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 23-23 | format/autofix | 088c969ddf | entity_temporal_memory_store: ( | entity_temporal_memory_store: MemoryProviderInstanceFactory[EntityTemp |

### `intergrax/memory/provider_qualification/checks/user_profile_store.py`

Mapped to: FRZ-DEBT-03 F2: module memory.user_profile_store (14). Old file: ruff codes I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 11 | format/autofix | file:088c969ddf | UserProfileStoreQualificationCheck, | (nothing) |
| 13-13 | format/autofix | 088c969ddf | (nothing) | UserProfileStoreQualificationCheck, |

### `intergrax/memory/provider_qualification/runner.py`

Mapped to: FRZ-DEBT-03 F2: module memory.user_profile_store (14). Old file: ruff codes I001, UP047; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 13 | format/autofix | file:088c969ddf | from intergrax.memory.contracts.procedural_memory import ProcedureMemo | (nothing) |
| 21-21 | format/autofix | 088c969ddf | (nothing) | from intergrax.memory.contracts.procedural_memory import ProcedureMemo |
| removed before 56 | format/autofix | file:088c969ddf | from intergrax.memory.contracts.session_turn_index import SessionTurnI | (nothing) |
| 100-100 | format/autofix | 088c969ddf | not item.passed and item.severity is MemoryProviderCheckSeverity.REQUI | not item.passed and item.severity is MemoryProviderCheckSeverity.REQUI |
| 123-123 | format/autofix | 088c969ddf | *{ | *{item.reason_code for item in check_results if not item.passed and it |
| 145-145 | format/autofix | 088c969ddf | item.capability in required | item.capability in required and item.status is MemoryProviderQualifica |
| 230-230 | format/autofix | 088c969ddf | observability: MemoryDiagnosticEmitter = field( | observability: MemoryDiagnosticEmitter = field(default_factory=default |
| 243-243 | format/autofix | 088c969ddf | capabilities = _sorted_capabilities( | capabilities = _sorted_capabilities(request.required_capabilities + re |
| 295-295 | format/autofix | 088c969ddf | ordered_results = tuple( | ordered_results = tuple(sorted(capability_results, key=lambda item: it |

### `intergrax/memory/resolver/resolver.py`

Mapped to: FRZ-DEBT-03 F2: module memory.user_profile_store (14). Old file: ruff codes I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 25 | format/autofix | file:088c969ddf | from intergrax.memory.contracts.memory_store_creation_context import ( | (nothing) |
| 49-49 | format/autofix | 088c969ddf | raise MemoryStorePluginResolutionError( | raise MemoryStorePluginResolutionError(f"Memory store plugin {plugin_i |
| 53-53 | format/autofix | 088c969ddf | raise MemoryStorePluginResolutionError( | raise MemoryStorePluginResolutionError(f"Memory store plugin {plugin_i |
| 56-56 | format/autofix | 088c969ddf | f"Memory store plugin {plugin_id!r} is {record.kind.value}, " | f"Memory store plugin {plugin_id!r} is {record.kind.value}, expected { |
| 63-63 | format/autofix | 088c969ddf | raise MemoryStorePluginResolutionError( | raise MemoryStorePluginResolutionError(f"Memory store plugin {plugin_i |
| 105-105 | format/autofix | 088c969ddf | raise MemoryStorePluginResolutionError( | raise MemoryStorePluginResolutionError(f"Memory store plugin {plugin_i |
| 122-122 | format/autofix | 088c969ddf | store = record.plugin_type.create_user_profile_store( | store = record.plugin_type.create_user_profile_store(_plugin_creation_ |
| 143-143 | format/autofix | 088c969ddf | store = record.plugin_type.create_entity_temporal_memory_store( | store = record.plugin_type.create_entity_temporal_memory_store(_plugin |
| 164-164 | format/autofix | 088c969ddf | store = record.plugin_type.create_procedural_memory_store( | store = record.plugin_type.create_procedural_memory_store(_plugin_crea |
| 185-185 | format/autofix | 088c969ddf | store = record.plugin_type.create_long_horizon_memory_store( | store = record.plugin_type.create_long_horizon_memory_store(_plugin_cr |
| 206-206 | format/autofix | 088c969ddf | store = record.plugin_type.create_session_storage( | store = record.plugin_type.create_session_storage(_plugin_creation_con |

### `intergrax/memory/stores/in_memory_user_profile_store.py`

Mapped to: FRZ-DEBT-03 F2: module memory.user_profile_store (14). Old file: ruff codes I001, UP006, UP035; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 7 | UP035 | file:088c969ddf | from typing import Dict, Tuple | (nothing) |
| 34-34 | UP006 | 088c969ddf | self._profiles: Dict[Tuple[str, str], UserProfile] = {} | self._profiles: dict[tuple[str, str], UserProfile] = {} |

### `intergrax/memory/user_profile_manager.py`

Mapped to: FRZ-DEBT-03 F2: module memory.user_profile_store (14). Old file: ruff codes E402, F401, I001, UP006, UP007, UP035, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 9-9 | UP035 | 088c969ddf | from typing import Optional, Dict, Any, List, Union | from typing import Any |
| removed before 12 | F401 | file:088c969ddf | from intergrax.memory.contracts.enterprise_memory_record import Memory | (nothing) |
| 23-29 | format/autofix | 088c969ddf | (nothing) | from intergrax.memory.memory_temporal import is_memory_entry_active |
| 80-93 | UP045 | 088c969ddf | self, | self, |
| removed before 137 | format/autofix | file:088c969ddf | (blank) | (nothing) |
| 148-149 | UP006, UP045 | 088c969ddf | score_threshold: Optional[float], | score_threshold: float \| None, |
| 170-172 | UP006 | 088c969ddf | by_id = { | by_id = {e.entry_id: e for e in profile.memory_entries if is_memory_en |
| removed before 196 | format/autofix | file:088c969ddf | (blank) | (nothing) |
| 201-203 | UP006, UP045 | 088c969ddf | top_k: Optional[int] = None, | top_k: int \| None = None, |
| 246-246 | UP045 | 088c969ddf | thr: Optional[float] | thr: float \| None |
| 283-283 | UP006 | 088c969ddf | filtered: List[tuple[str, float]] = [] | filtered: list[tuple[str, float]] = [] |
| 310-310 | format/autofix | 088c969ddf | by_id = { | by_id = {e.entry_id: e for e in profile.memory_entries if is_memory_en |
| 312-313 | UP006 | 088c969ddf | hits: List[UserProfileMemoryEntry] = [] | hits: list[UserProfileMemoryEntry] = [] |
| removed before 339 | format/autofix | file:088c969ddf | (blank) | (nothing) |
| 433-433 | format/autofix | 088c969ddf | profile.modified=True | profile.modified = True |
| 435-435 | format/autofix | 088c969ddf | profile.modified=False | profile.modified = False |
| 446-447 | UP006, UP007, UP045 | 088c969ddf | entry_or_content: Union[UserProfileMemoryEntry, str], | entry_or_content: UserProfileMemoryEntry \| str, |
| 482-483 | UP006, UP007, UP045 | 088c969ddf | entry_or_content: Union[UserProfileMemoryEntry, str], | entry_or_content: UserProfileMemoryEntry \| str, |
| 510-511 | UP006, UP045 | 088c969ddf | content: Optional[str] = None, | content: str \| None = None, |
| removed before 671 | format/autofix | file:088c969ddf | (blank) | (nothing) |
| removed before 699 | format/autofix | file:088c969ddf | (blank) | (nothing) |
| 727-727 | format/autofix | 088c969ddf | lines.append( | lines.append(f"Always answer in {prefs.preferred_language} unless expl |
| 739-739 | format/autofix | 088c969ddf | lines.append( | lines.append(f"Assume the default project context is: {prefs.default_p |
| 742-742 | format/autofix | 088c969ddf | lines.append( | lines.append("You are talking to a user. Use a helpful, concise, and t |
| removed before 745 | format/autofix | file:088c969ddf | (blank) | (nothing) |
| 763-763 | format/autofix | file:088c969ddf | (nothing) | (blank) |

### `intergrax/model_inference/adapters/remote_serving.py`

Mapped to: FRZ-DEBT-03 F2: name re-export remote_serving vision adapters (1). Old file: ruff codes F401, I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 5 | F401, I001 | file:8d5b8a6c83 | from intergrax.model_inference.adapters.huggingface_inference_vision i | (nothing) |
| 6-6 | F401 | 8d5b8a6c83 | from intergrax.model_inference.adapters.triton_vision import TritonVis | (blank) |

### `intergrax/rag/document_loaders/handlers/excel_smart_document_handler.py`

Mapped to: FRZ-CTR-02/06 A3 loaders import Docling provider (12). Old file: ruff codes F401, I001, UP006, UP035; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 13 | format/autofix | file:8906dd31c8 | (blank) | (nothing) |
| 15-15 | format/autofix | file:8906dd31c8 | (nothing) | (blank) |
| removed before 17 | format/autofix | file:8906dd31c8 | (blank) | (nothing) |
| 41-41 | format/autofix | 8906dd31c8 | return ( | return s.endswith(".xlsx") or s.endswith(".xls") or s.endswith(".csv") |
| 46-46 | UP006 | 8906dd31c8 | def build_parsers(self) -> List[BaseDocumentParser]: | def build_parsers(self) -> list[BaseDocumentParser]: |
| 48-48 | UP006 | 8906dd31c8 | parsers: List[BaseDocumentParser] = [] | parsers: list[BaseDocumentParser] = [] |
| 71-71 | format/autofix | file:8906dd31c8 | (nothing) | (blank) |

### `intergrax/rag/document_loaders/handlers/html_document_handler.py`

Mapped to: FRZ-CTR-02/06 A3 loaders import Docling provider (12). Old file: ruff codes I001, UP006, UP035; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 13-13 | format/autofix | 8906dd31c8 | (nothing) | from intergrax.rag.document_loaders.pipeline.document_handler_loading  |
| removed before 17 | format/autofix | file:8906dd31c8 | (blank) | (nothing) |
| 21-21 | format/autofix | 8906dd31c8 | return ( | return s.endswith(".html") or s.endswith(".htm") |
| 26-26 | UP006 | 8906dd31c8 | def build_parsers(self) -> List[BaseDocumentParser]: | def build_parsers(self) -> list[BaseDocumentParser]: |
| 28-28 | UP006 | 8906dd31c8 | parsers: List[BaseDocumentParser] = [] | parsers: list[BaseDocumentParser] = [] |
| 41-41 | format/autofix | file:8906dd31c8 | (nothing) | (blank) |

### `intergrax/rag/document_loaders/handlers/pdf_smart_document_handler.py`

Mapped to: FRZ-CTR-02/06 A3 loaders import Docling provider (12). Old file: ruff codes UP006, UP035; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 17 | format/autofix | file:8906dd31c8 | (blank) | (nothing) |
| 24-24 | format/autofix | 8906dd31c8 | ocr_max_pages: int \| None = None, | ocr_max_pages: int \| None = None, |
| 39-39 | UP006 | 8906dd31c8 | def build_parsers(self) -> List[BaseDocumentParser]: | def build_parsers(self) -> list[BaseDocumentParser]: |

### `intergrax/rag/retrieval/resolve.py`

Mapped to: FRZ-DEBT-03 F2: name create_default_reranker_registry_only (2). Old file: ruff codes I001, UP045; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 5 | format/autofix | file:8d5b8a6c83 | from typing import Optional | (nothing) |
| 25-27 | UP045 | 8d5b8a6c83 | profile: Optional[RagProfile] = None, | profile: RagProfile \| None = None, |

### `intergrax/rag/retrievers/engine/retriever_engine.py`

Mapped to: FRZ-DEBT-03 F2: module rag.retrievers.engine.retriever_execution (4). Old file: ruff codes I001, UP006, UP035, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 6 | UP035 | file:088c969ddf | from intergrax.utils import attribute_access | (nothing) |
| 23-23 | format/autofix | 088c969ddf | (nothing) | from intergrax.utils import attribute_access |
| 46-46 | UP045 | 088c969ddf | vector_circuit_breaker: Optional[RetrieverVectorCircuitBreaker] = None | vector_circuit_breaker: RetrieverVectorCircuitBreaker \| None = None, |
| 52-52 | UP045 | 088c969ddf | self._last_execution: Optional[RetrieverExecutionMetadata] = None | self._last_execution: RetrieverExecutionMetadata \| None = None |
| 55-55 | UP045 | 088c969ddf | def last_execution(self) -> Optional[RetrieverExecutionMetadata]: | def last_execution(self) -> RetrieverExecutionMetadata \| None: |
| 62-62 | UP006 | 088c969ddf | ) -> List[RetrievalHit]: | ) -> list[RetrievalHit]: |
| 70-70 | UP045 | 088c969ddf | last_error: Optional[RetrievalError] = None | last_error: RetrievalError \| None = None |
| 107-109 | format/autofix | 088c969ddf | channel_contributions=( | channel_contributions=(dict(graph_trace.channel_contributions) if grap |
| 143-143 | UP006 | 088c969ddf | ) -> List[RetrievalHit]: | ) -> list[RetrievalHit]: |

### `intergrax/rag/retrievers/pipeline/retriever_pipeline.py`

Mapped to: FRZ-DEBT-03 F2: module rag.retrievers.engine.retriever_execution (4). Old file: ruff codes I001, UP006, UP035; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 7-7 | UP035 | 088c969ddf | from typing import List, Sequence | from collections.abc import Sequence |
| removed before 21 | format/autofix | file:088c969ddf | from intergrax.rag.vectorstore.contracts.native_vectorstore import Vec | (nothing) |
| 34-34 | format/autofix | 088c969ddf | def __init__( | def __init__(self, engine: RetrieverEngine, *, embedding_manager: Base |
| 49-49 | format/autofix | 088c969ddf | metadata_filter: MetadataFilter \| None=None, | metadata_filter: MetadataFilter \| None = None, |
| 52-52 | UP006 | 088c969ddf | ) -> List[RetrievalHit]: | ) -> list[RetrievalHit]: |
| 80-81 | UP006 | 088c969ddf | retriever_id: str, | retriever_id: str, |
| 90-90 | format/autofix | file:088c969ddf | (nothing) | (blank) |

### `intergrax/rag/retrievers/retriever_manager.py`

Mapped to: FRZ-DEBT-03 F2: module rag.retrievers.engine.retriever_execution (4). Old file: ruff codes UP006, UP035; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 7-7 | UP035 | 088c969ddf | from typing import List, Sequence | from collections.abc import Sequence |
| 58-58 | UP006 | 088c969ddf | ) -> List[RetrievalHit]: | ) -> list[RetrievalHit]: |
| 77-77 | UP006 | 088c969ddf | ) -> List[RetrievalHit]: | ) -> list[RetrievalHit]: |
| 83-83 | format/autofix | file:088c969ddf | (nothing) | (blank) |

### `intergrax/runtime/architecture/__init__.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.architecture.context_engineering (4). Old file: ruff codes I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 31-31 | format/autofix | file:088c969ddf | (nothing) | AgentCertificationEvaluation, |
| removed before 33 | format/autofix | file:088c969ddf | AgentCertificationEvaluation, | (nothing) |
| removed before 37 | format/autofix | file:088c969ddf | ) | (nothing) |
| 45-55 | format/autofix | 088c969ddf | (nothing) | from intergrax.runtime.architecture.agent_promotion import ( |
| removed before 57 | format/autofix | file:088c969ddf | ArchitectureMetricThresholds, | (nothing) |
| 59-59 | format/autofix | 088c969ddf | (nothing) | ArchitectureMetricThresholds, |
| removed before 69 | format/autofix | file:088c969ddf | ) | (nothing) |
| removed before 106 | format/autofix | file:088c969ddf | ) | (nothing) |
| 122-129 | format/autofix | 088c969ddf | from intergrax.runtime.architecture.context_engineering import ( | from intergrax.runtime.architecture.cost_quota import ( |
| 131-136 | format/autofix | 088c969ddf | from intergrax.runtime.architecture.prompt_registry_governance import  | from intergrax.runtime.architecture.debt_governance import ( |
| 138-142 | format/autofix | 088c969ddf | from intergrax.runtime.architecture.prompt_composition import ( | from intergrax.runtime.architecture.evaluation_assets import ( |
| 144-150 | format/autofix | 088c969ddf | from intergrax.runtime.architecture.context_regression_benchmark impor | from intergrax.runtime.architecture.evaluation_automation import ( |
| 152-156 | format/autofix | 088c969ddf | from intergrax.runtime.architecture.retrieval_effectiveness import ( | from intergrax.runtime.architecture.evaluation_modes import ( |
| 158-162 | format/autofix | 088c969ddf | from intergrax.runtime.architecture.prompt_policy_overlay import ( | from intergrax.runtime.architecture.evaluation_registry_trends import  |
| 164-167 | format/autofix | 088c969ddf | from intergrax.runtime.architecture.prompt_regression_suite import ( | from intergrax.runtime.architecture.graph_provenance import ( |
| removed before 184 | format/autofix | file:088c969ddf | from intergrax.runtime.architecture.graph_provenance import ( | (nothing) |
| 192-274 | format/autofix | 088c969ddf | (nothing) | ) |

### `intergrax/runtime/architecture/context_regression_benchmark.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.architecture.context_engineering (4). Old file: ruff codes I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 13 | format/autofix | file:088c969ddf | ContextChunkSignal, | (nothing) |
| 72-72 | format/autofix | 088c969ddf | return { | return {case.case_id: evaluate_context_engineering(chunks=case.chunks) |

### `intergrax/runtime/capacity/control_plane_governance.py`

Mapped to: FRZ-CTR-02/06 A5 capacity runtime names backends (7). Old file: ruff codes none; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 198-198 | format/autofix | 82a4bf5b95 | remainder = resource_scope[len(tenant_prefix):] | remainder = resource_scope[len(tenant_prefix) :] |

### `intergrax/runtime/capacity/governed_capacity_mutation.py`

Mapped to: FRZ-CTR-02/06 A5 capacity runtime names backends (7). Old file: ruff codes I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 20-21 | format/autofix | 82a4bf5b95 | (nothing) | from intergrax.runtime.capacity.action_gate import CapacityActionGate |
| removed before 27 | format/autofix | file:82a4bf5b95 | K8S_DEPLOYMENT_RESOURCE_TYPE, | (nothing) |
| removed before 37 | format/autofix | file:82a4bf5b95 | from intergrax.runtime.capacity.action_gate import CapacityActionGate | (nothing) |
| removed before 44 | format/autofix | file:82a4bf5b95 | from intergrax.runtime.governance.control_plane_mutation_authorization | (nothing) |
| 47-49 | format/autofix | 82a4bf5b95 | (nothing) | ) |

### `intergrax/runtime/codecraft/substrate.py`

Mapped to: FRZ-DEBT-03 F2: module codecraft.profile (10). Old file: ruff codes I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 17-17 | format/autofix | 088c969ddf | (nothing) | from intergrax.integrations.registry.factory import resolve_from_profi |
| removed before 29 | format/autofix | file:088c969ddf | from intergrax.integrations.registry.factory import resolve_from_profi | (nothing) |

### `intergrax/runtime/diagnostics/functional_diagnostic_analyzer.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.diagnostics.functional_diagnostic_identity (8). Old file: ruff codes F401, I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 20-30 | format/autofix | 088c969ddf | (nothing) | from intergrax.contracts.functional_evidence import ( |
| 32-32 | format/autofix | 088c969ddf | (nothing) | _CONTRADICTION_LIMITATION, |
| removed before 45 | F401 | file:088c969ddf | from intergrax.contracts.functional_evidence import ( | (nothing) |
| removed before 47 | format/autofix | file:088c969ddf | ) | (nothing) |

### `intergrax/runtime/diagnostics/functional_diagnostic_specification.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.diagnostics.functional_diagnostic_identity (8). Old file: ruff codes I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 65-66 | format/autofix | 088c969ddf | PASS when selection matches ''expected_artifact_ref''; FAIL when selec | PASS when selection matches ''expected_artifact_ref''; FAIL when selec |
| 165-165 | format/autofix | 088c969ddf | f"checks[{index}].dependencies must contain <= " | f"checks[{index}].dependencies must contain <= {MAX_FUNCTIONAL_DIAGNOS |

### `intergrax/runtime/diagnostics/specifications/c1_rag_functional_diagnostic_specification.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.diagnostics.functional_diagnostic_identity (8). Old file: ruff codes I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 16-16 | format/autofix | 088c969ddf | (nothing) | CandidateExistsRequirement, |
| removed before 21 | format/autofix | file:088c969ddf | CandidateExistsRequirement, | (nothing) |
| removed before 27 | format/autofix | file:088c969ddf | from intergrax.contracts.functional_evidence import PipelineOperationS | (nothing) |

### `intergrax/runtime/diagnostics/specifications/q2_tool_selection_functional_diagnostic_specification.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.diagnostics.functional_diagnostic_identity (8). Old file: ruff codes I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 27-27 | format/autofix | 088c969ddf | from intergrax.contracts.functional_evidence import PipelineOperationS | from intergrax.tools.providers.workspace.service import WORKSPACE_SEAR |

### `intergrax/runtime/diagnostics/specifications/q3_web_search_functional_diagnostic_specification.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.diagnostics.functional_diagnostic_identity (8). Old file: ruff codes I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 27 | format/autofix | file:088c969ddf | from intergrax.contracts.functional_evidence import PipelineOperationS | (nothing) |
| 37-37 | format/autofix | 088c969ddf | Q3_EXPECTED_OFFICIAL_SOURCE_ARTIFACT = ( | Q3_EXPECTED_OFFICIAL_SOURCE_ARTIFACT = "url:https://www.python.org/dow |

### `intergrax/runtime/diagnostics/specifications/q4_model_routing_functional_diagnostic_specification.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.diagnostics.functional_diagnostic_identity (8). Old file: ruff codes I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 27 | format/autofix | file:088c969ddf | from intergrax.contracts.functional_evidence import PipelineOperationS | (nothing) |

### `intergrax/runtime/execution/agent_runtime_context_materializer.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.nexus.responses.response_schema (24). Old file: ruff codes none; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 20-20 | format/autofix | 088c969ddf | def build_context(self, request: RuntimeRequest) -> RuntimeContext: | def build_context(self, request: RuntimeRequest) -> RuntimeContext: .. |

### `intergrax/runtime/execution/agentic.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.nexus.responses.response_schema (24). Old file: ruff codes I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 17-17 | format/autofix | file:088c969ddf | (nothing) | require_active_execution_id, |
| removed before 19 | format/autofix | file:088c969ddf | require_active_execution_id, | (nothing) |
| 31-31 | format/autofix | 088c969ddf | ) -> AgentExecutionResult: | ) -> AgentExecutionResult: ... |
| 57-57 | format/autofix | 088c969ddf | raise RuntimeError( | raise RuntimeError("agentic RuntimeRequest run_id does not match activ |

### `intergrax/runtime/external_operations/redrive_external_operation_authority.py`

Mapped to: FRZ-CTR-01 A2 redrive table in contracts (6). Old file: ruff codes I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 11-11 | format/autofix | e9e59974f2 | ) | ExternalOperationState, |
| 208-210 | format/autofix | e9e59974f2 | if ( | if compute_trusted_effect_contract_binding_digest( |

### `intergrax/runtime/hooks/nexus_lifecycle_hooks.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.task.task_metadata_keys (15). Old file: ruff codes UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 9-9 | format/autofix | 088c969ddf | from typing import Any, Optional | from typing import Any |
| 39-39 | UP045 | 088c969ddf | extra: Optional[dict[str, Any]] = None, | extra: dict[str, Any] \| None = None, |
| 91-91 | UP045 | 088c969ddf | extra: Optional[dict[str, Any]] = None, | extra: dict[str, Any] \| None = None, |
| 108-108 | UP045 | 088c969ddf | extra: Optional[dict[str, Any]] = None, | extra: dict[str, Any] \| None = None, |
| 164-164 | format/autofix | 088c969ddf | raise NexusLifecycleHookError( | raise NexusLifecycleHookError(result.reason or f"hook blocked at {poin |
| 204-204 | format/autofix | 088c969ddf | EventSeverity.ERROR | EventSeverity.ERROR if kind.endswith("hook_error") or kind.endswith("h |

### `intergrax/runtime/human/escalation.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.task.task_metadata_keys (15). Old file: ruff codes F401; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 14 | F401 | file:088c969ddf | HumanResponseVerdict, | (nothing) |

### `intergrax/runtime/integrations/registry_v2.py`

Mapped to: FRZ-DEBT-03 F2: name build_contract_registry (2). Old file: ruff codes E501, F401, I001, UP040; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 17-17 | F401 | 8d5b8a6c83 | from collections.abc import Callable, Iterable, Mapping | from collections.abc import Iterable, Mapping |
| removed before 24 | F401 | file:8d5b8a6c83 | from intergrax.integrations.providers.layout import SLUG_CATEGORY | (nothing) |
| 31-32 | format/autofix | 8d5b8a6c83 | (nothing) | ) |
| 198-198 | format/autofix | 8d5b8a6c83 | return tuple( | return tuple(registration for registration in self.list_all() if regis |
| 202-202 | format/autofix | 8d5b8a6c83 | return tuple( | return tuple(registration for registration in self.list_all() if regis |
| 211-213 | E501 | 8d5b8a6c83 | def register_integration(registry: IntegrationRegistry, registration:  | def register_integration( |
| 298-298 | format/autofix | 8d5b8a6c83 | matches = tuple( | matches = tuple(candidate for candidate in entry.contract_specs if can |
| 300-300 | format/autofix | 8d5b8a6c83 | msg = ( | msg = f"Integration slug {normalized_slug!r} exposes multiple categori |
| 307-307 | format/autofix | 8d5b8a6c83 | msg = ( | msg = f"No canonical contract spec for slug {normalized_slug!r} / cate |
| 313-319 | E501 | 8d5b8a6c83 | if factory is not None or integration_class is not None or metadata or | if ( |
| 335-335 | format/autofix | 8d5b8a6c83 | supports_health_check | supports_health_check if supports_health_check is not None else regist |
| 353-353 | format/autofix | 8d5b8a6c83 | selected_slugs = { | selected_slugs = {_normalize_identity(slug, "slug") for slug in slugs} |
| 366-366 | format/autofix | 8d5b8a6c83 | return tuple( | return tuple(sorted(slug for slug, entry in catalog_snapshot().items() |

### `intergrax/runtime/nexus/context/memory_context_invocation.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.nexus.responses.response_schema (24). Old file: ruff codes none; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 148-148 | format/autofix | 088c969ddf | request.metadata[LTM_ENTRIES_METADATA_KEY] = [ | request.metadata[LTM_ENTRIES_METADATA_KEY] = [ltm_entry_row(entry) for |

### `intergrax/runtime/notifications/deliveries/delivery_ledger.py`

Mapped to: contract census red of ci full @ 0b69f4b8 (9c4870f6, F2 repair red) (1). Old file: ruff codes UP006, UP017, UP035, UP045; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 9-9 | UP035 | 9c4870f6d4 | from datetime import datetime, timezone | from datetime import UTC, datetime |
| 22-23 | UP006, UP045 | 9c4870f6d4 | last_error: Optional[str] = None | last_error: str \| None = None |
| 30-31 | UP006 | 9c4870f6d4 | self._receipts: List[DeliveryReceipt] = [] | self._receipts: list[DeliveryReceipt] = [] |
| 40-40 | UP006, UP045 | 9c4870f6d4 | payload_summary: Optional[Dict[str, str]] = None, | payload_summary: dict[str, str] \| None = None, |
| 63-63 | UP006, UP045 | 9c4870f6d4 | payload_summary: Optional[Dict[str, str]] = None, | payload_summary: dict[str, str] \| None = None, |
| 79-79 | UP006 | 9c4870f6d4 | def list_receipts(self, *, limit: int = 100) -> List[DeliveryReceipt]: | def list_receipts(self, *, limit: int = 100) -> list[DeliveryReceipt]: |
| 82-82 | UP006 | 9c4870f6d4 | def list_dead_letters(self, *, limit: int = 100) -> List[DeliveryRecei | def list_dead_letters(self, *, limit: int = 100) -> list[DeliveryRecei |
| 87-87 | UP017 | 9c4870f6d4 | return datetime.now(timezone.utc).isoformat() | return datetime.now(UTC).isoformat() |

### `intergrax/runtime/persistence/integration_profile_wiring.py`

Mapped to: FRZ-DEBT-03 F2: name sqlite_bundle_for_profile (1). Old file: ruff codes I001, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 14 | format/autofix | file:8d5b8a6c83 | from typing import Optional | (nothing) |
| 15-15 | format/autofix | 8d5b8a6c83 | (nothing) | from intergrax.contracts.run_trace_store import RunTraceStore |
| 17-17 | format/autofix | file:8d5b8a6c83 | (nothing) | from intergrax.integrations.registry.factory import resolve_from_profi |
| removed before 19 | format/autofix | file:8d5b8a6c83 | from intergrax.integrations.registry.factory import resolve_from_profi | (nothing) |
| removed before 23 | format/autofix | file:8d5b8a6c83 | from intergrax.contracts.run_trace_store import RunTraceStore | (nothing) |
| 38-38 | UP045 | 8d5b8a6c83 | ) -> Optional[SQLiteRuntimePersistenceBundle]: | ) -> SQLiteRuntimePersistenceBundle \| None: |
| 87-89 | I001 | file:8d5b8a6c83 | (nothing) | from intergrax.integrations.contracts.document_store import ( |
| removed before 92 | format/autofix | file:8d5b8a6c83 | ) | (nothing) |
| 116-116 | format/autofix | 8d5b8a6c83 | resolved = resolve_from_profile( | resolved = resolve_from_profile(profile, IntegrationCategory.OBSERVABI |
| 118-118 | format/autofix | 8d5b8a6c83 | return _validating( | return _validating(runtime_event_persistence_from_elasticsearch_backen |

### `intergrax/runtime/vendor_knowledge/__init__.py`

Mapped to: FRZ-DEBT-03 F2: name LiveCapabilityHandlerProtocolV1 (2). Old file: ruff codes I001; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 20-24 | format/autofix | 8d5b8a6c83 | (nothing) | from intergrax.runtime.vendor_knowledge.contracts import ( |
| removed before 40 | format/autofix | file:8d5b8a6c83 | ) | (nothing) |

### `intergrax/runtime/vendor_knowledge/live/registration.py`

Mapped to: FRZ-DEBT-03 F2: name LiveCapabilityHandlerProtocolV1 (2). Old file: ruff codes I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 15-15 | format/autofix | file:8d5b8a6c83 | (nothing) | LIVE_CONTRACT_VERSION, |
| removed before 17 | format/autofix | file:8d5b8a6c83 | LIVE_CONTRACT_VERSION, | (nothing) |
| 127-131 | format/autofix | 8d5b8a6c83 | if not isinstance(bundle.descriptor, LiveCapabilityDescriptorV1) or no | if ( |
| 200-201 | format/autofix | 8d5b8a6c83 | descriptors: dict[ | descriptors: dict[tuple[str, IntegrationCategory, str, str], LiveCapab |
| 244-244 | format/autofix | 8d5b8a6c83 | validated: list[ | validated: list[tuple[tuple[str, IntegrationCategory, str, str], LiveR |
| 258-259 | format/autofix | 8d5b8a6c83 | candidate.descriptor.capability_id | candidate.descriptor.capability_id == bundle.descriptor.capability_id |

### `intergrax/speech_adapters/registry/profile.py`

Mapped to: FRZ-DEBT-03 F2: module integrations.core.binding (11). Old file: ruff codes UP035; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 8-9 | UP035 | 088c969ddf | from typing import Any, Mapping | from collections.abc import Mapping |
| 93-93 | format/autofix | 088c969ddf | raise ValueError( | raise ValueError("ElevenLabs speech requires api_key in options, secre |
| 103-103 | format/autofix | 088c969ddf | return self.model_copy( | return self.model_copy(update={"options": merge_secrets_into_options(s |

### `intergrax/speech_adapters/registry/resolver.py`

Mapped to: FRZ-DEBT-03 F2: module integrations.core.binding (11). Old file: ruff codes I001, UP035; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 7-8 | UP035 | 088c969ddf | from typing import Any, Mapping | from collections.abc import Mapping |
| removed before 15 | format/autofix | file:088c969ddf | from intergrax.integrations.registry.factory import resolve_from_profi | (nothing) |

### `intergrax/tools/invocation_wiring.py`

Mapped to: FRZ-DEBT-03 F2: name ToolWiringOverlay aliases (1). Old file: ruff codes I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 16-18 | format/autofix | 8d5b8a6c83 | (nothing) | from intergrax.integrations.contracts.configured_relational_store_exec |
| removed before 25 | format/autofix | file:8d5b8a6c83 | ) | (nothing) |
| 66-66 | format/autofix | 8d5b8a6c83 | configured_relational_store_execution: ConfiguredRelationalStoreExecut | configured_relational_store_execution: ConfiguredRelationalStoreExecut |
| 110-115 | format/autofix | 8d5b8a6c83 | workspace=( | workspace=(invocation.workspace if invocation.workspace is not None el |
| 117-117 | format/autofix | 8d5b8a6c83 | memory_view=( | cost_quotas=(invocation.cost_quotas if invocation.cost_quotas is not N |
| 119-119 | format/autofix | 8d5b8a6c83 | invocation.sandbox_session | invocation.sandbox_session if invocation.sandbox_session is not None e |

### `intergrax/tools/providers/observability/contracts.py`

Mapped to: FRZ-CTR-02/06 A6 metrics tools say PromQL (3). Old file: ruff codes UP045; format needed: no.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 6-6 | format/autofix | 3d8ce94987 | from typing import Any, Optional | from typing import Any |
| 53-53 | UP045 | 3d8ce94987 | timestamp: Optional[str] = None | timestamp: str \| None = None |
| 76-76 | UP045 | 3d8ce94987 | name: Optional[str] = Field(default=None, description="Optional trace  | name: str \| None = Field(default=None, description="Optional trace na |
| 82-82 | UP045 | 3d8ce94987 | timestamp: Optional[str] = None | timestamp: str \| None = None |

### `intergrax/tools/providers/observability/service.py`

Mapped to: FRZ-CTR-01/02, FRZ-RPL-04 log search contract (4). Old file: ruff codes I001; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 5 | format/autofix | file:b38523c687 | from intergrax.utils import attribute_access | (nothing) |
| 26-26 | format/autofix | b38523c687 | (nothing) | from intergrax.utils import attribute_access |
| 48-48 | format/autofix | b38523c687 | points=[ | points=[MetricPointOutput(timestamp=point.timestamp, value=point.value |
| 68-68 | format/autofix | b38523c687 | points=[ | points=[MetricPointOutput(timestamp=point.timestamp, value=point.value |

### `intergrax/websearch/integration/langgraph_nodes.py`

Mapped to: FRZ-CFG-01/02 K-CFG-WEBSEARCH-DEFAULT (2). Old file: ruff codes I001, UP006, UP035, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 8-9 | UP035 | c279941dd2 | from typing import TypedDict, Optional, List, Dict, Any, Annotated | from typing import Annotated, Any, TypedDict |
| 14-14 | format/autofix | c279941dd2 | (nothing) | (blank) |
| 32-32 | format/autofix | c279941dd2 | (nothing) | (blank) |
| 34-36 | UP006, UP045 | c279941dd2 | user_question: Optional[str] | user_question: str \| None |
| 81-82 | format/autofix | c279941dd2 | top_k=None,       # use executor defaults | top_k=None,  # use executor defaults |
| 101-102 | format/autofix | c279941dd2 | top_k=None,       # use executor defaults | top_k=None,  # use executor defaults |

### `intergrax/websearch/pipeline/search_and_read.py`

Mapped to: FRZ-CFG-01/02 K-CFG-WEBSEARCH-DEFAULT (2). Old file: ruff codes I001, UP006, UP035, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 6 | UP035 | file:52e9ce5ed3,088c969ddf,c279941dd2 | from typing import Iterable, List, Optional, Sequence | (nothing) |
| 8-8 | format/autofix | c279941dd2 | (nothing) | from collections.abc import Iterable, Sequence |
| 10-12 | format/autofix | c279941dd2 | (nothing) | from intergrax.websearch.fetcher.extractor import extract_advanced, ex |
| 16-16 | format/autofix | file:52e9ce5ed3,088c969ddf,c279941dd2 | from intergrax.websearch.providers.base import WebSearchProvider | from intergrax.websearch.utils.dedupe import simple_dedupe_key |
| removed before 18 | format/autofix | file:52e9ce5ed3,088c969ddf,c279941dd2 | from intergrax.websearch.utils.dedupe import simple_dedupe_key | (nothing) |
| 43-43 | UP006 | c279941dd2 | self._providers: List[WebSearchProvider] = list(providers) | self._providers: list[WebSearchProvider] = list(providers) |
| 56-56 | UP006 | c279941dd2 | def search_all(self, spec: QuerySpec) -> List[SearchHit]: | def search_all(self, spec: QuerySpec) -> list[SearchHit]: |
| 70-70 | UP006 | c279941dd2 | hits: List[SearchHit] = [] | hits: list[SearchHit] = [] |
| 78-78 | UP045 | c279941dd2 | async def _fetch_one(self, hit: SearchHit) -> Optional[WebDocument]: | async def _fetch_one(self, hit: SearchHit) -> WebDocument \| None: |
| 124-124 | UP006 | c279941dd2 | hits: List[SearchHit], | hits: list[SearchHit], |
| 126-126 | UP006 | c279941dd2 | ) -> List[WebDocument]: | ) -> list[WebDocument]: |
| 142-142 | format/autofix | c279941dd2 | limited_hits = hits[:max(0, top_n_fetch)] | limited_hits = hits[: max(0, top_n_fetch)] |
| 146-146 | UP006 | c279941dd2 | docs: List[WebDocument] = [d for d in results if d and d.is_valid()] | docs: list[WebDocument] = [d for d in results if d and d.is_valid()] |
| 150-150 | UP006 | c279941dd2 | unique_docs: List[WebDocument] = [] | unique_docs: list[WebDocument] = [] |
| 170-170 | UP006 | c279941dd2 | ) -> List[WebDocument]: | ) -> list[WebDocument]: |
| 194-194 | UP006 | c279941dd2 | ) -> List[WebDocument]: | ) -> list[WebDocument]: |

### `intergrax/websearch/service/websearch_executor.py`

Mapped to: FRZ-CTR-02/06 A1 web search binds concrete providers (3). Old file: ruff codes I001, UP006, UP035, UP045; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| removed before 7 | UP035 | file:c279941dd2,257fecd19e | from typing import List, Optional | (nothing) |
| removed before 13 | format/autofix | file:c279941dd2,257fecd19e | from intergrax.websearch.providers.base import WebSearchProvider | (nothing) |
| 42-42 | UP045 | 257fecd19e | query_cache: Optional[InMemoryQueryCache] = None, | query_cache: InMemoryQueryCache \| None = None, |
| removed before 86 | format/autofix | file:c279941dd2,257fecd19e | (blank) | (nothing) |
| removed before 117 | format/autofix | file:c279941dd2,257fecd19e | (blank) | (nothing) |
| 120-124 | UP045 | 257fecd19e | top_k: Optional[int] = None, | top_k: int \| None = None, |
| 141-147 | UP006, UP045 | 257fecd19e | top_k: Optional[int] = None, | top_k: int \| None = None, |
| 168-168 | UP045 | 257fecd19e | cache_key: Optional[QueryCacheKey] = None | cache_key: QueryCacheKey \| None = None |
| 198-204 | UP006, UP045 | 257fecd19e | top_k: Optional[int] = None, | top_k: int \| None = None, |

### `scripts/ci/check_langchain_free_core_install.py`

Mapped to: FRZ-DEBT-03 F2: module rag.vectorstore.providers.inmemory_vectorstore (2). Old file: ruff codes I001, UP017; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 7-7 | format/autofix | file:088c969ddf | (nothing) | import importlib.abc |
| removed before 9 | format/autofix | file:088c969ddf | import importlib.abc | (nothing) |
| 14-14 | format/autofix | 088c969ddf | from datetime import datetime, timezone | from datetime import UTC, datetime |
| removed before 19 | format/autofix | file:088c969ddf | (blank) | (nothing) |
| 43-43 | format/autofix | 088c969ddf | return any( | return any(normalized == prefix or normalized.startswith(f"{prefix}-") |
| 63-63 | format/autofix | 088c969ddf | raise GateFailure( | raise GateFailure("forbidden LangChain/LangGraph distributions install |
| 70-70 | format/autofix | 088c969ddf | leaked = [ | leaked = [dependency for dependency in dependencies if _is_forbidden_n |
| 72-72 | format/autofix | 088c969ddf | raise GateFailure( | raise GateFailure("[project].dependencies contains LangChain/LangGraph |
| 97-97 | format/autofix | 088c969ddf | sys.path[:] = [ | sys.path[:] = [entry for entry in sys.path if not entry or Path(entry) |
| 107-107 | format/autofix | file:088c969ddf | (nothing) | import intergrax.llm.messages |
| removed before 109 | format/autofix | file:088c969ddf | import intergrax.llm.messages | (nothing) |
| 159-159 | format/autofix | 088c969ddf | response = concrete.generate_messages( | response = concrete.generate_messages([ChatMessage(role="user", conten |
| 168-168 | format/autofix | 088c969ddf | module = importlib.import_module( | module = importlib.import_module("intergrax.llm_adapters.providers.ope |
| 240-240 | format/autofix | 088c969ddf | "RAG_CONSUMER_REGRESSION_FOUND: " | f"RAG_CONSUMER_REGRESSION_FOUND: canonical native RAG imported optiona |
| 349-349 | UP017 | 088c969ddf | created_at_utc=datetime.now(timezone.utc), | created_at_utc=datetime.now(UTC), |
| 369-370 | format/autofix | 088c969ddf | raise GateFailure( | raise GateFailure(f"CORE_DEPENDENCY_LEAK_FOUND: stage={name} imported  |
| 372-372 | format/autofix | 088c969ddf | raise GateFailure( | raise GateFailure(f"stage={name} failed with {type(exc).__name__}: {ex |
| 377-377 | format/autofix | 088c969ddf | print( | print(f"[gate] LangChain-free core installation gate platform={sys.pla |

### `scripts/docs/generate_integration_usage_docs.py`

Mapped to: FRZ-CTR-02/06 A6 metrics port promql (43). Old file: ruff codes E501; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 952-952 | E501 | 0e423ed1ea | "example": "search = create_exa_search_provider(api_key=\"...\")\nhits | "example": 'search = create_exa_search_provider(api_key="...")\nhits = |
| 962-962 | format/autofix | 0e423ed1ea | "example": "store = create_weaviate_vector_store(url=\"https://...\",  | "example": 'store = create_weaviate_vector_store(url="https://...", co |
| 972-972 | format/autofix | 0e423ed1ea | "example": "store = create_milvus_vector_store(url=\"http://localhost: | "example": 'store = create_milvus_vector_store(url="http://localhost:1 |
| 1015-1015 | format/autofix | 0e423ed1ea | "example": "obs = create_datadog_observability_backend(api_key=\"...\" | "example": 'obs = create_datadog_observability_backend(api_key="...")' |
| 1025-1025 | format/autofix | 0e423ed1ea | "example": "obs = create_clickhouse_observability_backend(base_url=\"h | "example": 'obs = create_clickhouse_observability_backend(base_url="ht |
| 1059-1059 | format/autofix | 0e423ed1ea | "example": "bus = create_temporal_message_bus(connection_string=\"loca | "example": 'bus = create_temporal_message_bus(connection_string="local |
| 1069-1069 | format/autofix | 0e423ed1ea | "example": "bus = create_nats_message_bus(connection_string=\"nats://l | "example": 'bus = create_nats_message_bus(connection_string="nats://lo |
| 1079-1079 | E501 | 0e423ed1ea | "example": "graph = create_neo4j_graph_store(base_url=\"bolt://localho | "example": 'graph = create_neo4j_graph_store(base_url="bolt://localhos |
| 1089-1089 | format/autofix | 0e423ed1ea | "example": "store = create_snowflake_relational_store(dsn=\"snowflake: | "example": 'store = create_snowflake_relational_store(dsn="snowflake:/ |
| 1099-1099 | format/autofix | 0e423ed1ea | "example": "store = create_supabase_relational_store(dsn=\"postgresql: | "example": 'store = create_supabase_relational_store(dsn="postgresql:/ |
| 1122-1122 | format/autofix | 0e423ed1ea | "example": "blobs = create_filesystem_object_storage(root_dir=\"build/ | "example": 'blobs = create_filesystem_object_storage(root_dir="build/l |
| 1132-1132 | format/autofix | 0e423ed1ea | "example": "notify = create_discord_notification_channel(base_url=\"ht | "example": 'notify = create_discord_notification_channel(base_url="htt |
| 1193-1193 | format/autofix | 0e423ed1ea | "example": "obs = create_helicone_observability_backend(api_key=\"sk-. | "example": 'obs = create_helicone_observability_backend(api_key="sk-.. |
| 1203-1203 | format/autofix | 0e423ed1ea | "example": "obs = create_posthog_observability_backend(api_key=\"phc_. | "example": 'obs = create_posthog_observability_backend(api_key="phc_.. |
| 1213-1213 | format/autofix | 0e423ed1ea | "example": "obs = create_braintrust_observability_backend(api_key=\".. | "example": 'obs = create_braintrust_observability_backend(api_key="... |
| 1223-1223 | format/autofix | 0e423ed1ea | "example": "obs = create_signoz_observability_backend(base_url=\"http: | "example": 'obs = create_signoz_observability_backend(base_url="http:/ |
| 1233-1233 | format/autofix | 0e423ed1ea | "example": "obs = create_honeycomb_observability_backend(api_key=\"... | "example": 'obs = create_honeycomb_observability_backend(api_key="..." |
| 1243-1243 | format/autofix | 0e423ed1ea | "example": "obs = create_arize_observability_backend(api_key=\"...\")" | "example": 'obs = create_arize_observability_backend(api_key="...")', |
| 1253-1253 | format/autofix | 0e423ed1ea | "example": "obs = create_phoenix_observability_backend(base_url=\"http | "example": 'obs = create_phoenix_observability_backend(base_url="http: |
| 1263-1263 | format/autofix | 0e423ed1ea | "example": "obs = create_wandb_observability_backend(api_key=\"...\")" | "example": 'obs = create_wandb_observability_backend(api_key="...")', |
| 1273-1273 | format/autofix | 0e423ed1ea | "example": "obs = create_opensearch_observability_backend(base_url=\"h | "example": 'obs = create_opensearch_observability_backend(base_url="ht |
| 1283-1283 | format/autofix | 0e423ed1ea | "example": "pd = create_pagerduty_notification_channel(api_key=\"routi | "example": 'pd = create_pagerduty_notification_channel(api_key="routin |
| 1293-1293 | format/autofix | 0e423ed1ea | "example": "og = create_opsgenie_notification_channel(api_key=\"...\") | "example": 'og = create_opsgenie_notification_channel(api_key="...")', |
| 1303-1303 | E501 | 0e423ed1ea | "example": "tracker = create_gitlab_issue_tracker(base_url=\"https://g | "example": 'tracker = create_gitlab_issue_tracker(base_url="https://gi |
| 1313-1313 | format/autofix | 0e423ed1ea | "example": "store = create_vespa_vector_store(url=\"http://localhost:8 | "example": 'store = create_vespa_vector_store(url="http://localhost:80 |
| 1339-1340 | format/autofix | 0e423ed1ea | **Category:** ''{provider['category']}'' | **Category:** ''{provider["category"]}'' |
| 1346-1346 | format/autofix | 0e423ed1ea | {provider['env']} | {provider["env"]} |
| 1351-1351 | format/autofix | 0e423ed1ea | from intergrax.integrations.providers.{category_folder}.{slug}.bundle  | from intergrax.integrations.providers.{category_folder}.{slug}.bundle  |
| 1353-1353 | format/autofix | 0e423ed1ea | {provider['example'].rstrip()} | {provider["example"].rstrip()} |
| 1358-1358 | format/autofix | 0e423ed1ea | {provider['notes']} | {provider["notes"]} |

### `scripts/maintenance/check_ce_canonical_semantic_handles.py`

Mapped to: FRZ-DEBT-03 F2: module runtime.context_lifecycle.message_sequence_execution_port (4). Old file: ruff codes none; format needed: yes.

| lines | rules | commit | old first line | new first line |
| --- | --- | --- | --- | --- |
| 36-36 | format/autofix | 088c969ddf | HANDLE_GET_PATTERN = re.compile( | HANDLE_GET_PATTERN = re.compile(r"\.handles\.get\(\s*[\"']([^\"']+)[\" |
| 51-51 | format/autofix | 088c969ddf | FORBIDDEN_RUNTIME_ANNOTATIONS = re.compile( | FORBIDDEN_RUNTIME_ANNOTATIONS = re.compile(r"runtime:\s*(Any\|object\| |
| 150-150 | format/autofix | 088c969ddf | violations.append( | violations.append("message_sequence_artifact.py must import message_se |

## A2. Candidate hand repairs of lint the gate cannot autofix

| path | lines | rules | commit | new first line |
| --- | --- | --- | --- | --- |
| `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 104-104 | UP046 | 8d5b8a6c83 | class FanOutItemFailure(Generic[ResultT]):  # noqa: UP046 |
| `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 126-126 | UP046 | 8d5b8a6c83 | class FanOutItem(Generic[RequestT]):  # noqa: UP046 |
| `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 135-135 | UP046 | 8d5b8a6c83 | class FanOutRequest(Generic[RequestT]):  # noqa: UP046 |
| `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 144-144 | UP046 | 8d5b8a6c83 | class FanOutItemOutcome(Generic[ResultT]):  # noqa: UP046 |
| `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 169-169 | UP046 | 8d5b8a6c83 | class FanOutResult(Generic[ResultT]):  # noqa: UP046 |
| `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 231-231 | UP047 | 8d5b8a6c83 | def _normalize_orchestration_outcomes(  # noqa: UP047 |
| `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 261-261 | UP046 | 8d5b8a6c83 | class BoundedMultiAgentFanOutService(Generic[RequestT, ResultT]):  # n |
| `intergrax/contracts/scaling_policy.py` | 12-12 | UP042 | 23787478bc | class ScalingTarget(StrEnum): |
| `intergrax/contracts/scaling_policy.py` | 19-21 | UP042 | 23787478bc | class ScalingActionKind(StrEnum): |
| `intergrax/integrations/_shared/p5/factories.py` | 448-448 | F841 | 0e423ed1ea | HttpIntegrationConfig.from_env(env_prefix, **config_overrides) |
| `intergrax/integrations/_shared/runtime_cutover_templates.py` | 11-13 | E501 | 0e423ed1ea | "protocol_import": ( |
| `intergrax/integrations/_shared/runtime_cutover_templates.py` | 55-58 | E501 | 0e423ed1ea | "protocol_import": ( |
| `intergrax/integrations/_shared/runtime_cutover_templates.py` | 193-195 | E501 | 0e423ed1ea | "protocol_import": ( |
| `intergrax/integrations/_shared/runtime_cutover_templates.py` | 211-213 | E501 | 0e423ed1ea | "protocol_import": ( |
| `intergrax/integrations/core/slug.py` | 14-14 | UP007 | 088c969ddf | SlugInput = Union[  # noqa: UP007 |
| `intergrax/integrations/providers/document_parser/docling/config.py` | 12-11 | UP042 | file:8906dd31c8 | (nothing) |
| `intergrax/integrations/providers/observability_backend/arize/integration.py` | 53-54 | E501 | 0e423ed1ea | Legacy catalog factory (create_arize_observability_backend) owns catal |
| `intergrax/integrations/providers/observability_backend/braintrust/integration.py` | 73-74 | E501 | 0e423ed1ea | Legacy catalog factory (create_braintrust_observability_backend) owns  |
| `intergrax/integrations/providers/observability_backend/clickhouse/integration.py` | 56-57 | E501 | 0e423ed1ea | Legacy catalog factory (create_clickhouse_observability_backend) owns  |
| `intergrax/integrations/providers/observability_backend/datadog/integration.py` | 54-55 | E501 | 0e423ed1ea | Legacy catalog factory (create_datadog_observability_backend) owns cat |
| `intergrax/integrations/providers/observability_backend/elasticsearch/integration.py` | 64-65 | E501 | 0e423ed1ea | Legacy catalog factory (create_elasticsearch_integration) owns catalog |
| `intergrax/integrations/providers/observability_backend/grafana/integration.py` | 54-55 | E501 | 0e423ed1ea | Legacy catalog factory (create_grafana_observability_backend) owns cat |
| `intergrax/integrations/providers/observability_backend/helicone/integration.py` | 53-54 | E501 | 0e423ed1ea | Legacy catalog factory (create_helicone_observability_backend) owns ca |
| `intergrax/integrations/providers/observability_backend/honeycomb/integration.py` | 56-57 | E501 | 0e423ed1ea | Legacy catalog factory (create_honeycomb_observability_backend) owns c |
| `intergrax/integrations/providers/observability_backend/influxdb/integration.py` | 54-55 | E501 | 0e423ed1ea | Legacy catalog factory (create_influxdb_observability_backend) owns ca |
| `intergrax/integrations/providers/observability_backend/langfuse/integration.py` | 53-54 | E501 | 0e423ed1ea | Legacy catalog factory (create_langfuse_observability_backend) owns ca |
| `intergrax/integrations/providers/observability_backend/langsmith/integration.py` | 55-56 | E501 | 0e423ed1ea | Legacy catalog factory (create_langsmith_observability_backend) owns c |
| `intergrax/integrations/providers/observability_backend/loki/integration.py` | 54-55 | E501 | 0e423ed1ea | Legacy catalog factory (create_loki_observability_backend) owns catalo |
| `intergrax/integrations/providers/observability_backend/mlflow/integration.py` | 54-55 | E501 | 0e423ed1ea | Legacy catalog factory (create_mlflow_observability_backend) owns cata |
| `intergrax/integrations/providers/observability_backend/newrelic/integration.py` | 54-55 | E501 | 0e423ed1ea | Legacy catalog factory (create_newrelic_observability_backend) owns ca |
| `intergrax/integrations/providers/observability_backend/opensearch/integration.py` | 83-84 | E501 | 0e423ed1ea | Legacy catalog factory (create_opensearch_observability_backend) owns  |
| `intergrax/integrations/providers/observability_backend/opentelemetry_collector/integration.py` | 58-59 | E501 | 0e423ed1ea | Legacy catalog factory (create_opentelemetry_collector_observability_b |
| `intergrax/integrations/providers/observability_backend/otel/integration.py` | 54-55 | E501 | 0e423ed1ea | Legacy catalog factory (create_otel_observability_backend) owns catalo |
| `intergrax/integrations/providers/observability_backend/phoenix/integration.py` | 53-54 | E501 | 0e423ed1ea | Legacy catalog factory (create_phoenix_observability_backend) owns cat |
| `intergrax/integrations/providers/observability_backend/posthog/integration.py` | 54-55 | E501 | 0e423ed1ea | Legacy catalog factory (create_posthog_observability_backend) owns cat |
| `intergrax/integrations/providers/observability_backend/prometheus/integration.py` | 66-67 | E501 | 0e423ed1ea | Legacy catalog factory (create_prometheus_integration) owns catalog qu |
| `intergrax/integrations/providers/observability_backend/sentry/integration.py` | 57-58 | E501 | 0e423ed1ea | Legacy catalog factory (create_sentry_observability_backend) owns cata |
| `intergrax/integrations/providers/observability_backend/signoz/integration.py` | 54-55 | E501 | 0e423ed1ea | Legacy catalog factory (create_signoz_observability_backend) owns cata |
| `intergrax/integrations/providers/observability_backend/splunk/integration.py` | 54-55 | E501 | 0e423ed1ea | Legacy catalog factory (create_splunk_observability_backend) owns cata |
| `intergrax/integrations/providers/observability_backend/tempo/integration.py` | 54-55 | E501 | 0e423ed1ea | Legacy catalog factory (create_tempo_observability_backend) owns catal |
| `intergrax/integrations/providers/observability_backend/wandb/integration.py` | 53-54 | E501 | 0e423ed1ea | Legacy catalog factory (create_wandb_observability_backend) owns catal |
| `intergrax/integrations/providers/search_provider/bing/__init__.py` | 63-63 | F821 | 86fa92ccf7 | return _BingSearchProvider |
| `intergrax/integrations/providers/search_provider/google_cse/__init__.py` | 65-67 | F401 | 088c969ddf,86fa92ccf7 | from intergrax.integrations.providers.search_provider.google_cse.adapt |
| `intergrax/integrations/providers/search_provider/google_cse/__init__.py` | 69-69 | F821 | 86fa92ccf7 | return _GoogleCSESearchProvider |
| `intergrax/memory/provider_qualification/runner.py` | 175-175 | UP047 | 088c969ddf | async def _qualify_typed_capability(  # noqa: UP047 |
| `intergrax/memory/user_profile_manager.py` | 45-47 | E402 | 088c969ddf | from intergrax.rag.retrieval.retrieval_service import RetrievalService |
| `intergrax/runtime/integrations/registry_v2.py` | 42-44 | UP040 | 8d5b8a6c83 | IntegrationCapability: TypeAlias = PlatformIntegrationCapability  # no |
| `scripts/docs/generate_integration_usage_docs.py` | 50-52 | E501 | 0e423ed1ea | "notes": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 60-63 | E501 | 0e423ed1ea | "env": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 135-138 | E501 | 0e423ed1ea | "env": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 291-293 | E501 | 0e423ed1ea | "notes": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 431-434 | E501 | 0e423ed1ea | "env": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 447-450 | E501 | 0e423ed1ea | "notes": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 458-462 | E501 | 0e423ed1ea | "env": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 478-481 | E501 | 0e423ed1ea | "notes": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 489-492 | E501 | 0e423ed1ea | "env": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 508-511 | E501 | 0e423ed1ea | "notes": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 519-522 | E501 | 0e423ed1ea | "env": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 530-533 | E501 | 0e423ed1ea | "notes": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 542-545 | E501 | 0e423ed1ea | "env": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 552-555 | E501 | 0e423ed1ea | "notes": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 563-566 | E501 | 0e423ed1ea | "env": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 574-577 | E501 | 0e423ed1ea | "notes": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 595-598 | E501 | 0e423ed1ea | "notes": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 676-679 | E501 | 0e423ed1ea | "notes": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 748-751 | E501 | 0e423ed1ea | "env": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 786-788 | E501 | 0e423ed1ea | "notes": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 796-798 | E501 | 0e423ed1ea | "env": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 828-831 | E501 | 0e423ed1ea | "env": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 874-877 | E501 | 0e423ed1ea | "env": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 928-931 | E501 | 0e423ed1ea | "notes": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 940-942 | E501 | 0e423ed1ea | "example": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 992-995 | E501 | 0e423ed1ea | "example": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 1034-1037 | E501 | 0e423ed1ea | "env": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 1047-1050 | E501 | 0e423ed1ea | "notes": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 1108-1111 | E501 | 0e423ed1ea | "env": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 1141-1144 | E501 | 0e423ed1ea | "env": ( |
| `scripts/docs/generate_integration_usage_docs.py` | 1181-1183 | E501 | 0e423ed1ea | "example": ( |

## Commits named above

- 088c969ddf AFS-W7-05: FRZ-DEBT-03 remove uninventoried compatibility surfaces
- 0e423ed1ea fix(integrations): name the metrics port argument query, not promql (AFS-W7-05-P157)
- 0f0d7a1ce7 AFS-W7-05-P192: hand shipped hosts a durable human decision store
- 23787478bc AFS-W7-05-P152: make the scaling policy targets and actions backend-neutral
- 257fecd19e AFS-W7-05-P144: apply the changed-paths format to the touched files
- 3d8ce94987 fix(observability): generic metrics tools no longer say the query is PromQL (AFS-W7-05-P158)
- 52e9ce5ed3 AFS-W7-05-P202: restore the surfaces whose removal changed pinned sources
- 82a4bf5b95 refactor(capacity): name deployment and worker pool instead of concrete backends (AFS-W7-05-P156)
- 86fa92ccf7 AFS-W7-05: FRZ-DEBT-03 repair defects hidden by lint suppressions
- 8906dd31c8 fix(rag): document loaders stop importing the Docling provider package (AFS-W7-05-P150)
- 8d5b8a6c83 AFS-W7-05: FRZ-DEBT-03 remove remaining unused and wrapper aliases
- 9c4870f6d4 AFS-W7-05: FRZ-DEBT-03 keep the delivery receipt duplicate visible to the contract census
- 9d0e184a1d AFS-W7-05: FRZ-DEBT-03 remove the marketplace tenant isolation facade
- b38523c687 AFS-W7-05-P167: log search tool consumes a log search contract
- c279941dd2 AFS-W7-05-P175: select web search providers explicitly and fail closed
- e0239fb82d AFS-W7-05: FRZ-DEBT-03 remove the federation completeness compatibility re-export
- e9e59974f2 AFS-W7-05-P145: move sanctioned redrive effect declarations and bindings out of contracts

## B. Lint exemption comments added in f8085e40f4..4b391807e5 (held and not held)

25 added; 1 further `noqa` comment on a changed line already existed in the old file and is not listed. `droppable` was tested by removing that one comment from the 4b391807e5 content and running `ruff check` on it.

| path | line | comment | scope | held | droppable without touching other lines |
| --- | --- | --- | --- | --- | --- |
| `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 104 | `# noqa: UP046` | line | held | no: dropping it alone raises 1 ruff violation(s) (UP046@104); other lines or code must change |
| `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 126 | `# noqa: UP046` | line | held | no: dropping it alone raises 1 ruff violation(s) (UP046@126); other lines or code must change |
| `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 135 | `# noqa: UP046` | line | held | no: dropping it alone raises 1 ruff violation(s) (UP046@135); other lines or code must change |
| `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 144 | `# noqa: UP046` | line | held | no: dropping it alone raises 1 ruff violation(s) (UP046@144); other lines or code must change |
| `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 169 | `# noqa: UP046` | line | held | no: dropping it alone raises 1 ruff violation(s) (UP046@169); other lines or code must change |
| `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 231 | `# noqa: UP047` | line | held | no: dropping it alone raises 1 ruff violation(s) (UP047@231); other lines or code must change |
| `intergrax/agent_distribution/bounded_multi_agent_fanout.py` | 261 | `# noqa: UP046` | line | held | no: dropping it alone raises 1 ruff violation(s) (UP046@261); other lines or code must change |
| `intergrax/integrations/core/slug.py` | 14 | `# noqa: UP007` | line | held | no: dropping it alone raises 1 ruff violation(s) (UP007@14); other lines or code must change |
| `intergrax/integrations/providers/relational_store/sqlite/plugin.py` | 3 | `# ruff: noqa: E501` | file-wide | held | no: dropping it alone raises 1 ruff violation(s) (E501@19); other lines or code must change |
| `intergrax/memory/provider_qualification/runner.py` | 175 | `# noqa: UP047` | line | held | no: dropping it alone raises 1 ruff violation(s) (UP047@175); other lines or code must change |
| `intergrax/memory/user_profile_manager.py` | 45 | `# noqa: E402` | line | held | no: dropping it alone raises 1 ruff violation(s) (E402@45); other lines or code must change |
| `intergrax/memory/user_profile_manager.py` | 46 | `# noqa: E402` | line | held | no: dropping it alone raises 1 ruff violation(s) (E402@46); other lines or code must change |
| `intergrax/memory/user_profile_manager.py` | 47 | `# noqa: E402` | line | held | no: dropping it alone raises 1 ruff violation(s) (E402@47); other lines or code must change |
| `intergrax/runtime/integrations/registry_v2.py` | 3 | `# ruff: noqa: E501` | file-wide | held | yes: ruff check reports nothing new without it |
| `intergrax/runtime/integrations/registry_v2.py` | 42 | `# noqa: UP040` | line | held | no: dropping it alone raises 1 ruff violation(s) (UP040@42); other lines or code must change |
| `intergrax/runtime/integrations/registry_v2.py` | 43 | `# noqa: UP040` | line | held | no: dropping it alone raises 1 ruff violation(s) (UP040@43); other lines or code must change |
| `intergrax/runtime/integrations/registry_v2.py` | 44 | `# noqa: UP040` | line | held | no: dropping it alone raises 1 ruff violation(s) (UP040@44); other lines or code must change |
| `platform_proofs/scenarios/verified_product_identification/arena/integration/embedding_port.py` | 1 | `# ruff: noqa: E501` | file-wide | not held | no: dropping it alone raises 1 ruff violation(s) (E501@9); other lines or code must change |
| `platform_proofs/scenarios/verified_product_identification/dataset/data_pack/application/embedding_diagnostics/analyzer.py` | 1 | `# ruff: noqa: E501` | file-wide | not held | no: dropping it alone raises 8 ruff violation(s) (E501@21, E501@32, E501@40, E501@48, E501@52, E501@58); other lines or code must change |
| `platform_proofs/scenarios/verified_product_identification/qualification/integration/microbenchmark.py` | 1 | `# ruff: noqa: E501` | file-wide | not held | no: dropping it alone raises 1 ruff violation(s) (E501@80); other lines or code must change |
| `scripts/docs/generate_integration_usage_docs.py` | 3 | `# ruff: noqa: E501` | file-wide | held | no: dropping it alone raises 1 ruff violation(s) (E501@983); other lines or code must change |
| `scripts/docs/redistribute_architecture_canon.py` | 2 | `# ruff: noqa: E501` | file-wide | held | no: dropping it alone raises 24 ruff violation(s) (E501@19, E501@24, E501@25, E501@26, E501@27, E501@30); other lines or code must change |
| `tests/unit/platform_proofs/scenarios/verified_product_identification/test_embedding_arena_execution_environment.py` | 1 | `# ruff: noqa: E501` | file-wide | not held | no: dropping it alone raises 2 ruff violation(s) (E501@8, E501@196); other lines or code must change |
| `tests/unit/platform_proofs/scenarios/verified_product_identification/test_platform_vector_search_adapter.py` | 1 | `# ruff: noqa: E501` | file-wide | not held | no: dropping it alone raises 4 ruff violation(s) (E501@18, E501@30, E501@33, E501@45); other lines or code must change |
| `tests/unit/runtime/integrations/test_contract_registry_v2.py` | 2 | `# ruff: noqa: E501` | file-wide | not held | yes: ruff check reports nothing new without it |

`pyproject.toml` is unchanged in this range, so no per-file or global ignore was added there.
