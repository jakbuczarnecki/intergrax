# Preparation read at G2 f8085e40, second leg (not a verdict)

Package WP-H. Item AFS-W7-05-P143. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
Tree read: `f8085e40f474460bf00fa8cc0357d539f4cecd53`. Earlier files are unchanged. This file is not a verdict and changes no row status; it counts for nothing until a verdict is stated at a pinned M3. The repair package being built was not read. Paths are under `intergrax/` unless they start with another root.

## Part A: complete fact list for FRZ-CTR-01, FRZ-CTR-02, FRZ-CTR-06

### Scope and rules I apply

- The criterion text of the freeze checklist is applied as written: CTR-01 "consumers depend on contracts", CTR-02 "concrete provider leakage = 0", CTR-06 "contracts do not encode concrete vendor/runtime implementation".
- The `Scope` lines of `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` (row sections) are narrower: CTR-01 adapter capability flags; CTR-02 `ollama` SDK use and provider switches; CTR-06 `HostDeploymentProfile`, `ollama` SDK use and the replaceability owner. If a verdict is bounded to those lines, facts A1 to A5 are outside it. I do not bound it, as in my earlier legs.
- Ruled out: enum or string provider switches (OD-AF-35 O3, OD-AF-28 R20).
- "Provider" means a replaceable vendor or backend implementation, not the platform's own tool and skill packages.
- A consumer importing a concrete provider does not fail when the module is the implementation or adapter of that backend, a composition root, bootstrap or command entry point, or a proof or evaluation harness for it.
- A vendor name in a contract fails when the contract's behaviour or admitted values are bound to one implementation with no neutral path. A vendor name used only as a selectable identity, with a neutral path beside it, does not fail.

### Facts that would each fail a row

| No | Rows | Fact, file and line | Cause key | Smallest closing action | Held path |
| --- | --- | --- | --- | --- | --- |
| A1 | CTR-01, CTR-02 (MEDIUM) | `websearch/service/websearch_executor.py` lines 14-15, 101, 108: a service builds `GoogleCSEProvider` and `BingWebProvider` itself; `websearch/integration/langgraph_nodes.py` line 75 takes that default | K2 | default providers through the integration catalog (repair unit named in the brief) | yes |
| A2 | CTR-02, CTR-06 (LOW) | `contracts/external_operation_redrive_trusted_effect_contracts.py` lines 34, 51, 62, 73 and about 93-139: sanctioned effects and binding tables of concrete tool implementations; an unlisted tool is rejected | K1 | move declarations and tables to the runtime side (repair unit named in the brief) | yes |
| A3 | CTR-01, CTR-02 (LOW) | `rag/document_loaders/config/document_loader_config.py` line 7 imports `DoclingIntegrationConfig` and `DoclingMode` from the concrete provider package and builds the config from the environment; four handlers import `DoclingMode` through it (`handlers/pdf_smart_document_handler.py` line 9, `doc_` 7, `excel_` 9, `html_document_handler.py` 10) | K2 | define the mode in the document-parser contract (or profile) and let the provider and the loaders import it from there; take the values from the profile | yes |
| A4 | CTR-02, CTR-06 (LOW) | `distributed/contracts/kv_store.py` lines 13-17: the neutral KV contract's durability attestation admits only two Redis settings | K3 | move the mechanism enum and attestation to the Redis provider, or give the contract neutral values | yes |
| A5 | CTR-02, CTR-06 (LOW) | `contracts/scaling_policy.py` lines 14, 20, 21: the closed target and action sets name a Celery pool and a Kubernetes deployment as the only worker and deployment targets | K3 | neutral names (worker pool, deployment), with the backend chosen at the runtime side | yes |

A3 to A5 are not new in this delta. I did not report them at 9d91c812; A1 and A3 were also missed or left unweighed there.

### The items my first leg left "seen and not counted"

| Item | Fails a row? | Why |
| --- | --- | --- |
| Two `runtime/external_operations` modules import the provenance check from `tools/providers/http` | No | A first-party tool of the platform, not a replaceable vendor or backend; the qualification check belongs to that one tool |
| `DoclingMode` re-export | Yes (A3) | Consumers of the loading capability import a type and configuration from a concrete provider package; a zero-leakage criterion does not admit it |
| Eight registered EBH2A-D debt entries | No | They import utilities, execution result and LLM profile data types, security helpers and a priority enum; none is a vendor or backend implementation. They stay layering debt. The vendor default of `LLMProfile.lab()` is outside the freeze claim (OD-AF-26 R3, DF-055) |

### Vendor names in contracts that I decided do not fail

`LLMProvider` enum (string slugs and registration stay open); `LLMProviderExtensions` per-vendor optional slices (a provider without them conforms); `integrations/contracts/shipped_manifests.py` and `cloud_platform_defaults.py` (presets and overridable defaults); Tier-3 environment presets; `BudgetNotifyChannel.SLACK` (beside neutral channels); deployment target kinds in `applications/contracts/application_registry.py`. A strict "no vendor name anywhere in contracts" reading would fail these; I do not apply it, now or at M3.

### Also read, no failing fact

- Vendor SDK imports outside provider packages: LLM SDK gate list clean; the rest are Celery workers and bootstrap, LangGraph and LangChain adapters, a Docling chunking strategy, `tiktoken`, OpenAI response types in the OpenAI-compatible mapping, two proof scripts.
- Other direct importers of provider modules: persistence and queue implementations, vector-store and search re-exports, bootstrap and command modules, evaluation harnesses, the vendor-knowledge area.
- `rag/embedding/runtime/tokenizer_codec.py` takes the concrete `HFEmbeddingProvider` but has no caller; not counted.
- The A4-012 dossier is a document owed (as in my verdict), not a failing fact of these three rows.

Completeness: within the method above I judge the list complete; not read are relative and computed imports, concrete classes outside `providers` directories constructed by consumers, public protocols outside `contracts` directories or `contracts.py`, and vendor names my name lists do not contain.

## Part B: rows the delta may disturb

| Row | Verdict at 9d91c812 | Result of this read | Places read | Reason | To confirm at M3 |
| --- | --- | --- | --- | --- | --- |
| FRZ-CTR-03 | PASS | WOULD PASS at this tree | `integrations/contracts/document_parser.py`, gate scope, OD-AF-28 R7 | The new `dict[str, Any]` return is outside the ruled surface (`intergrax/contracts`); it is an opaque backend result with no product caller | CTR-03 gate run |
| FRZ-TYP-02 | PASS | WOULD PASS at this tree | same, ratchet gate scope | Same bound: the `Any` ceiling is measured on `intergrax/contracts`, where the delta adds none | ratchet run |
| FRZ-CTR-05 | PASS | WOULD PASS at this tree | the two new protocols, both adapters' diff, my R1-R3 rubric | `MediaDownloader` (download) and `MediaTranscriber` (transcribe) each have one subject; neither widens a port | rubric re-applied at M3; `OD-AF-35 O9` had excluded the row at an earlier pin |
| FRZ-CMP-08 | PASS | NOT DETERMINABLE, class O | shim fixture, DF-202, `multimedia/audio_loader.py` | The heuristic hit on `document_parser.py` is pinned as pending, not accepted by the Operator. On substance I see a speech-translation port method, not a parallel authority; the audio shim now delegates to the catalog | Operator answer; needs run `tests/qualification/compat_x` at M3 |
| FRZ-CMP-05 | PASS | WOULD PASS at this tree | delta file list, earlier probes named in my verdict | The policy surface stands; the delta tightens admission of entry points and was not read line by line | needs run `tests/qualification/compat_x` (plugin provider probes) at M3; `ci full` does not run it |
| FRZ-BND-05 | PASS | WOULD PASS at this tree | added provider imports in `applications` and `runtime`, gate diffs | New provider imports are in the named vendor-knowledge area (and the two redrive modules, see above); the three gates are unchanged and switches are ruled out | gate runs at M3 |

The repair units named in the brief will move code in `websearch`, `contracts` and `runtime`; rows CTR-03, TYP-02, CTR-05, CMP-08 and BND-05 need a read of that delta.

## Limits

- Static reading only; no test, pytest, gate or replay run. Scans ran in my own worktree on a `git archive` export of G2.
- Regression gate run 51694359741: job conclusions read (`governance-fast`, `adas-tests`, `ci-smoke` success); JUnit artifacts not read, so I did not confirm which row gates each job runs.
- Not read: PT-Q02 report beyond matching lines, RB-2 g7 findings, deferred rows other than DF-202 and DF-055.
- Outside this leg and not re-read: `runtime/codecraft` imports the underscore module `tools/providers/sandbox/_session` (a private-implementation question for FRZ-BND-04).
