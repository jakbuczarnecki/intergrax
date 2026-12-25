# Independent row audit WP-C (family RPL, 4 rows) at the M3 candidate 9d91c8120c

## 1. Header

- Package: WP-C. Family: RPL (FRZ-RPL-01..04). Owning W7 tasks: AFS-W7-18 (with AFS-W7-04). Item: AFS-W7-05-P72.
- Audited SHA (NEW): `9d91c8120c83b6de36e1d7f164f78e351ee97002`.
- Documents read at HEAD `a804d6593af265adb1da876f7bfa9343d6b3f91d`; `git diff --name-only NEW HEAD` lists only `docs/`.
- Run-index branch `afs-w7-05-p70-run-index`: not published on origin when this file was written; it is not relied on. Every cited node is in a CI JUnit at NEW or in the auditor's own run (section 8).
- These verdicts are prepared for a pin at exactly NEW. They become W7 row verdicts only if M3 is pinned to that SHA.
- A RPL row verdict is prepared for the same pin as the PT-VBN verdict and counts only together with it. PT-VBN verdict at NEW: branch `afs-w7-04-p01-pt-vbn`, head `31d84352fb1966717cd79119785f53f83ab2e496` (the auditor's own earlier work).
- Independence: I wrote none of the code, tests, documents or evidence audited here. The PT-VBN verdict cited above is an independent audit record, not audited evidence.
- Agent identifier: added by the recorder.
- This file changes no row status.

## 2. Counts

| rows | PASS | FAIL | NOT DETERMINABLE | outside W7 | recorded exclusions |
| --- | --- | --- | --- | --- | --- |
| 4 | 3 | 1 | 0 | 0 | 0 |

## 3. Row verdicts

Run names: `pt_v03` = CI run 51553964131, JUnit `ebh_5.xml` (checkout of NEW, shown in the PT-VBN record); `own` = `WP_C_rpl04_gates.xml` (section 8). `EBH5` = `tests/qualification/ebh_5/`. All nodes listed are passed, none skipped.

| FRZ_ID | verdict | evidence at NEW (node names with run name, file:line) | delta reading | gap class and closing action |
| --- | --- | --- | --- | --- |
| FRZ-RPL-01 | PASS | Criterion: a representative default provider can be replaced. pt_v03: `test_ebh5_pkgc_v2_relational_sqlite_duckdb_dual_slug` (EBH5 `test_ebh_5_behavioral_package_c_v2.py:22`; both slugs resolved through `resolve_from_profile`, `_package_c_v2_primitives.py:95`); `test_ebh5_pkgc_v2_dual_slug_integration[integration.vector_store]` (`:35`, inmemory/lancedb); `test_ebh5_behavioral_relational_store_sqlite_via_sanctioned_profile` (`test_ebh_5_behavioral_proofs.py:262`); `test_ebh5_pkgc_llm_chat_completion` (`test_ebh_5_behavioral_package_c.py:151`). Fail-closed: `test_ebh5_pkgc_v2_relational_unregistered_fail_closed` (`..._v2.py:26`), `test_ebh5_behavioral_relational_store_negative_unregistered_provider_fail_closed` (`..._proofs.py:275`). | The one mapped file, `test_ebh_5_behavioral_proofs.py`, adds only an autouse pristine-catalog fixture (test isolation). The row property is not touched. | None. |
| FRZ-RPL-02 | PASS | Criterion: a custom implementation is proven to work. pt_v03: `test_ebh5_behavioral_kv_external_plugin_via_sanctioned_composition` (`..._proofs.py:373`; `CustomMemoryKvPlugin` registered with `register_integration_plugin`, then set/get); `test_ebh5_behavioral_kv_manifest_slug_alternate` (`:393`); `test_ebh5_pkgc_plugin_llm_adapter_registry` (`..._package_c.py:179`; adapters registered with `LLMAdapterRegistry.register_from_spec`, `_qualification_llm_adapters.py`). Fail-closed: `test_ebh5_behavioral_kv_negative_unregistered_plugin_fail_closed` (`..._proofs.py:383`). | Same fixture-only change. Not touched. | None. |
| FRZ-RPL-03 | PASS | Criterion: replacement works through sanctioned composition, not only through patching. pt_v03: the RPL-01 and RPL-02 nodes select providers by registration plus `IntegrationProfile` / `resolve_from_profile`; also `test_ebh5_behavioral_int_config_sqlite_strategy_via_generic_service` (`..._proofs.py:154`) with `..._negative_unsupported_strategy_fail_closed` (`:208`). Static reading at HEAD: no `monkeypatch.setattr`, `monkeypatch.setitem`, `mock.patch`, `patch.object`, `MagicMock` or `setattr(` in EBH5; `monkeypatch` is used there only for environment variables. No gate enforces this absence (section 9). | Same fixture-only change; it resets the catalog and patches no provider. Not touched. | None. |
| FRZ-RPL-04 | FAIL | Criterion (NEG-P): switching a vendor or backend does not require a consumer edit. Green but narrow: own `test_nt_bnd_05_2_provider_imports_stay_on_the_closed_list` (`tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py:161`), `test_neg_p_rpl_04_queue_worker_call_sites_bind_message_consumer_contract` (`test_nt_rpl_red_first_probes.py:31`), `test_nt_wf_c01..c05` (`tests/unit/applications/test_wf_colocated_drain_protocol.py:75-214`), `test_ebh_3_dependency_ownership_gate.py`. Contradicting code path: `intergrax/multimedia/video_loader.py:9-12,56-58` (section 4). | No mapped test file concerns this path. `intergrax/multimedia` is unchanged between OLD and NEW. | Not a NOT DETERMINABLE row. See section 4. |

## 4. FAIL rows

### FRZ-RPL-04, severity MEDIUM

Rationale for the severity: the path is registered by default and contradicts the criterion; no security, tenancy or data-integrity effect was found.

Path, read at NEW:

1. `intergrax/rag/document_loaders/bootstrap/default_loader.py:58` registers `VideoSmartDocumentHandler` in the default handler registry.
2. `handlers/video_smart_document_handler.py:63` builds `VideoSmartParser`; `parsers/video_smart_parser.py:48` builds `VideoSmartLoader`. All three carry Whisper-named parameters (`whisper_model_size`, `whisper_language`).
3. `intergrax/multimedia/video_smart_loader.py:86-93` calls `transcribe_to_vtt`.
4. `intergrax/multimedia/video_loader.py:9-12` imports the concrete `whisper` and `yt_dlp` provider modules; lines 56-58 build `WhisperIntegrationConfig` and call `transcribe_media_to_vtt`. No profile, slug, registry or injected port takes part.
5. `intergrax/multimedia/audio_loader.py:11-14` has the same direct binding (no in-repo production importer was found for it).

Why this contradicts the row: `whisper` and `yt_dlp` are providers under `integrations/providers/document_parser`, and the EBH-5 inventory records `integration.document_parser` as extensibility promised YES, core change to switch CONFIG_ONLY. Changing the transcription or download vendor on this path requires editing the consumer. OD-AF-26 R5 withdraws the promise only for `application.composition_root` and `prodq.colocated_runtime_adapter_isinstance`.

Why the green gates do not see it: the closed-list gate scans `intergrax/runtime`, `intergrax/applications`, `applications`, `agents` and the relocated application modules (`test_rw_bnd05_provider_switch_gate.py:24`), not the rest of `intergrax/`.

Reproduction (static, at NEW): `git show 9d91c8120c83b6de36e1d7f164f78e351ee97002:intergrax/multimedia/video_loader.py`, lines 9-12 and 39-59. No runtime reproduction was made.

Known-red register: no row (`known_red_register.v1.json` has no entry naming this path). No deferred finding found either; this is a new finding.

Closing action (one of, decided outside this audit): a code change that selects the transcription and download provider through a contract resolved at composition, with a node proving a switch without a consumer edit; or a recorded Operator scope ruling that these two multimedia helpers carry no replaceability promise. For the first option note that `ElevenLabsSpeechAdapter.transcribe` (`intergrax/speech_adapters/providers/elevenlabs_speech.py`) raises `NotImplementedError`, so it is not a ready alternative.

Read and not counted against the row:

- Concrete-type checks on the colocated deployment adapter (`production_lifecycle.py`, `strict_production_serving_launcher.py`): the concern is ruled fixed/internal (R5).
- `queue_worker_wiring.py` `isinstance(SQLiteIdempotencyStore)`: an injectable `worker_idempotency_store_opener` allows another ledger without a consumer edit.
- `websearch_executor.py` default Google CSE / Bing construction: the `providers` list is injectable.
- `rag/vectorstore/providers/*`, `websearch/providers/*`, `queueing/providers/kafka/*`, `collaborative_work` / `autonomous_work` PostgreSQL repositories: treated as wrappers or backend-specific implementations, not consumers.

## 5. Operator questions (class O)

None required by a verdict. The optional scope ruling named in section 4 is an alternative closing action, not a condition for reading the verdict.

## 6. Document edits owed and unsupported claims

D-IN edit owed: `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`, row `FRZ-RPL-04` (line 335), "delta" column.

- Current text: "Operator disposition of OD-EBH5-06 / F02-14 isinstance debt (recorded as TRACKED DEBT affecting FRZ-RPL-04 global closure)."
- Replacement: "OD-EBH5-06 superseded by OD-AF-26 R5 and OD-AF-35 O8 (promise withdrawn as fixed/internal; not tracked debt). Open: `intergrax/multimedia/video_loader.py` and `audio_loader.py` bind the whisper and yt_dlp providers directly (WP-C audit at 9d91c8120c)."

Unsupported claims in the checklist cells (`PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`, rows FRZ-RPL-01..04, from line 151):

- All four cells cite scoped results at older SHAs and name no test node at NEW. Nothing in them was used as evidence here.
- RPL-02, "AW-7C-P1-ARCH": "replaceable without AW-core branching at design level" is a design statement, not a custom implementation proof.
- RPL-04, "HARNESS-W5" / "HARNESS-W6": "without rewriting export consumers" and "does not modify W6 consumer contracts" are scoped to those consumers; they do not support a platform-wide no-consumer-change statement.
- RPL-01..04 cells do not cite the EBH-5 behavioral nodes or the NT-BND-05-2 gate on which a verdict at NEW rests.

Other finding, not a row verdict: `test_ebh_5_rpl_g_regression_gates.py` declares `_FORBIDDEN_PATTERNS` and no test uses it.

## 7. Family requirements, in order

1. PT-VBN verdict at the same pin (prepared: branch and head in section 1).
2. M3 pinned to exactly NEW.
3. AFS-W3-17 dependency of AFS-W7-18: its RPL-04 test is green at NEW (own run).
4. FRZ-RPL-04 gap closed as named in section 4, before any RPL-04 promotion.
5. Promotion by the owning W7 step (AFS-W7-18); not by this file.

## 8. Own runs

One run, once, at HEAD (tree equal to NEW outside `docs/`), because these nodes were in no JUnit at NEW that was available to the auditor.

```
uv run --extra dev-ci --extra dev-unit-cert pytest tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py tests/unit/architecture/test_rw_bnd05_provider_switch_gate_negative_control.py tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py tests/unit/architecture/test_nt_rpl_red_first_probes.py tests/unit/applications/test_wf_colocated_drain_protocol.py -q -rs -p no:randomly --basetemp=.tmp/pt/rpl --junitxml=.tmp/w7rows/WP_C_rpl04_gates.xml
```

Exit code 0. Result line: `41 passed in 82.02s (0:01:22)`.

- JUnit as produced: sha256 `a1444504acc5b67bbcfeb30bc549c53b63f0c9d3ae99d593085f47ebac395646`.
- Published copy `WP_C_rpl04_gates.xml` (only `hostname` replaced by `redacted`): sha256 `890530af79c2e07e3ff535268740d5e87e81faed2e49105d3521d0a8b2c0a276`.

## 9. Not checked

- The run index (not published).
- Nodes behind the scoped checklist claims (INT-CONFIG-REAL-X-CERT, AW-7C-P1-ARCH, HARNESS-W5/W6, CE-01, TRACE-X-P5-R2-P2) and the matrix program tasks PT-Q12, PT-FRZ-RR, PT-D02.
- PDC refs PDC-D1-R015, PDC-D3-R016, PDC-D8-R015 beyond the matrix text.
- An exhaustive consumer-by-consumer coupling review: concrete provider imports were searched in `intergrax/` outside `runtime`, `applications` and `integrations`; runtime, applications and agents rely on the closed-list gate, whose listed modules were not reviewed one by one. Direct vendor SDK imports that bypass `integrations` were not searched.
- Monkeypatch absence outside `tests/qualification/ebh_5/`.
- A runtime reproduction of the RPL-04 finding; live vendor backends.
