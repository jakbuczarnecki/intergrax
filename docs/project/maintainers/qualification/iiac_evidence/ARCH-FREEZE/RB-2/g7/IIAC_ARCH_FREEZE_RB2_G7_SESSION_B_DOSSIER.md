# IIAC Session B audit - ARCH-FREEZE RB-2 round g7

| Field | Value |
|---|---|
| Role | independent-quality-auditor (Session B) |
| auditor_session_id | `aed9407bdd783b333` |
| Mandate | AFS-W7-05-P135: audit of the delta G6..G2C |
| Audited commit | `f8085e40f474460bf00fa8cc0357d539f4cecd53` |
| Audited tree | `b98703dd6ed735b4cfa1b2fb7a8e4a9f3db9c625` |
| Previous audited G6 | `ac333eac83a428f0db1f986fe63234cfb826320f` |
| Pin state | G2 pinned by the delegate under OD-AF-51 (record OD-AF-58), not ratified by the Operator |
| Policy | IIAC-2026-11-05.1 (IIAC-GOV-1) |
| Verdict | **PASS** |

## 1. Authority

The auditor authored none of the audited changes, repaired nothing, modified no tracked file, committed nothing and pushed nothing. It is not the certifier, the PT-Q02 auditor, the activation delegate or the G2 pin delegate. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

## 2. Scope and method

Write set: every file changed G6..G2C in the held paths, listed in `audit_scope.json`: 64 files, +1284/-556 (intergrax 57, applications 6, scripts 1, agents 0; 63 modified, 1 added). `.github`, `pyproject.toml`, `uv.lock` and the IIAC protocol document are unchanged. The held-path diff was read in full at G2C. 15 non-merge commits touch held paths and their union covers all 64 files. Reports of other audits were not used.

## 3. Commit by commit

| # | Commit | Product change (held paths) | Answers | Holds as claimed / weakens anything | Tests changed with it |
|---|---|---|---|---|---|
| 1 | 97a22094ce (P107) | Class B catalog tool provenance assertion and its tool set moved from the contracts module to tools/providers/http; two runtime callers follow | contracts must not import concrete tools | Same logic (one message string joined); callers all import the new location. Removes a contracts-to-tools import. No weakening | test_ebh_2a gate: adds an any-depth import check with a seeded negative |
| 2 | 75ba10ef9f (P89) | check_arch_freeze_manifest_drift.py | manifest generator accuracy | See "Scripts" | test_check_arch_freeze_manifest_drift |
| 3 | 725e71e123 (P108) | Document parser contract and whisper / yt_dlp providers; new registry/media_resolution.py; multimedia loaders resolve through the integration catalog | multimedia modules bound to concrete providers | Resolution is by catalog with isinstance checks that fail closed; audio translate/VTT configuration preserved. No tenant or secret change | test_rw_ctr_media_provider_contract |
| 4 | f3a140bbe1 (P89) | drift generator follow-up | same as 2 | See "Scripts" | test_check_arch_freeze_manifest_drift |
| 5 | c7a77c2abb (P110) | Single admission step (core/plugins/admission.py), first_party, plugin_env, host runtime config and environment wiring | FRZ-SEC-06 | New fail-closed step for third-party entry points | entry_point_distribution, test_sec_06_entry_point_admission_step |
| 6 | f32bcdfd82 (P115) | context_wiring, integration_wiring | FRZ-SEC-06 for supply catalog and host helpers | context catalog now keyed on wiring_fails_closed (PRODUCT or STRICT) | two supply provenance tests |
| 7 | 992dfc9e8d (P113) | Decision composition, decision wiring, decision pre-load admission | FRZ-SEC-06 for decision plugins | Admission precedes all four load sites in decision_plugin_composition | decision composition / admission / provenance tests |
| 8 | f054c5ab25 (P114) | Execution authority and budget registries, tool selection and invocation pattern registries and their callers | FRZ-SEC-06 for runtime policies and tools | require_entry_point_admitted before load; default require True | execution and tool provenance tests |
| 9 | 7e9f21103a (P116) | Vendor knowledge composition, LWA connected source wiring | FRZ-SEC-06 for vendor knowledge | All raw entry points admitted from metadata before any load; rejection raises. LWA production route leaves discovery off | contribution catalog, seam qualification (lab posture passes require False) |
| 10 | d3137c5bb5 (P112) | Policy wiring, contribution and rule plugin loader | FRZ-SEC-06 for policy plugins | Admission before load; rejected names skipped | policy loader and provenance tests |
| 11 | 0e3c688b2e (P111) | Memory and RAG wiring, resolvers and bootstraps | FRZ-SEC-06 for memory and RAG | Admission before load; a fail-closed posture raises for a third party without provenance. A skip is by entry-point name, which errs on the safe side | memory, RAG and provenance tests |
| 12 | 72fb8c7666 (P117) | Harness runtime, runtime config bridge, environment wiring, governed contractor factory injection | provenance forwarded from the composition root | Posture and provenance reach the builders | test_sec_06_root_provenance_forwarding and related |
| 13 | b8e7db9db1 | first_party.py: recognition by name and shipped module | FRZ-SEC-06 first-party binding | Superseded by 15 | first_party tests |
| 14 | fca028eaa1 | first_party.py: targets limited to objects the platform module defines | blocking review finding (rule too wide) | Superseded by 15 | first_party recognition test |
| 15 | f8085e40f4 | first_party.py: only the declared platform entry points | blocking audit finding (rule too wide) | Narrowest of the three; see FRZ-SEC-06 | first_party recognition, binding and admission tests |

Commits that change only tests, fixtures or documents are outside the write set. The test column lists what the delta changed; apart from the matrix in section 7 none of those tests was run, and they were not all read in full.

## 4. FRZ-SEC-06 (entry-point provenance, OD-PDC-SCOPE-07)

**Answer.** On a posture that requires provenance, no path reached by a production composition root loads an unattested third-party entry point. A posture requires provenance when `wiring_fails_closed` is true (PRODUCT profile or STRICT execution mode, `applications/_shared/wiring_posture.py`); `RuntimeConfig.require_plugin_provenance` defaults to True.

Paths checked, all of which read entry points through `discovery.select_entry_points` (the only `importlib.metadata.entry_points` call in intergrax):

- Catalog bootstrap (integrations, tools, skills): raises `PLUGIN_TRUST_POLICY_MISSING` when required and no provenance; with provenance partitions before load. The environment wiring passes the posture; skill and tool wiring discover only with provenance.
- Context catalog, security defense providers: same rule; the application wiring passes the posture; the other callers do not discover.
- Decision plugins (4 load sites), policy contribution and rule loaders, memory resolver and RAG loaders, execution authority and budget registries, tool selection and invocation pattern registries, vendor knowledge contribution catalog: admission precedes load.

Qualifications. (i) Several lower-level defaults still do not require provenance (`bootstrap_catalogs`, `bootstrap_context_catalog`, `SecurityDefenseAdmissionPolicy`, `register_plugins_with_report`); the protection rests on callers passing the posture or not discovering, which holds for the callers found. (ii) Three public helpers have no admission step (F-G7-03). (iii) On a LAB, non-strict posture an unattested third party is admitted by design. (iv) Where no digest resolver is composed, installed content is not re-hashed.

**First-party recognition** (`core/plugins/first_party.py`): the normalised distribution name must be `intergrax-ai` and the (group, name, value) triple must be one of three declared platform entry points. `pyproject.toml` declares exactly those three `intergrax.*` entry points and `test_sec_06_first_party_recognition.py` asserts the equality in both directions. `load_first_party_binding` requires exactly one distinct value and otherwise raises. The rule rests on installed metadata: the docstring states that files written into the platform package directory, or code already running in the process, are outside what it detects.

## 5. Boundaries, tenant isolation, secrets, sandbox, gates

- No added line in the delta imports top-level `agents` or `applications` from `intergrax/`, and no `agents/` file changed. One contracts-to-tools import is removed.
- The diff shows no change to tenant isolation, secret handling, sandbox execution or an import allowlist.
- Removed or loosened checks: the only loosening found is the drift generator's R4 exemption (section 6), which aligns it with the existing gate. No test file is deleted or renamed and no skip or xfail marker is added; removed assertion lines that were sampled in the policy, admission and gate tests are reformatting, and in the five largest modified decision and memory test files the counts of assert statements, raises checks and test functions did not decrease (AST count at G6 and G2C). The loader tests that now pass `require_provenance=False` state the lab posture explicitly.

## 6. Scripts, .github, build

`check_arch_freeze_manifest_drift.py` is not an IIAC governance file. (i) Its R4 layer rule now exempts `intergrax.integrations.contracts` from the agents direct-import violation; `check_agent_registry_bypass.py`, unchanged, already accepts that prefix. (ii) It reads the not-composed declarations and names `check_not_composed_reachability.py --closed-world`; both files exist and `test_afs_not_composed_closed_world.py` invokes the gate. (iii) The rest is provenance text in generated output. `.github`, `pyproject.toml` and `uv.lock` are unchanged.

## 7. Test matrix

(a) exit 0: 117 passed, 1 skipped in 631.53s (0:10:31). (b) exit 0: 82 passed in 283.46s. Both at G2C, run concurrently, no xdist. Activation verifier exit 0: IIAC policy activation: IN_FORCE @ IIAC-2026-11-05.1 from ecae3ff92e969a63870ce9e362105e6d0fa900a4; IIAC product qualification @ HEAD: IN_FORCE_PRODUCT_NOT_CERTIFIED (63 product paths since ac333eac83a428f0db1f986fe63234cfb826320f). Full commands in `test_matrix.txt`.

## 8. Findings

| ID | Severity | Title |
|---|---|---|
| F-G7-01 | INFO | Retrieval-poisoning filter quarantines nothing on the default ingest path (accepted limitation OD-AF-49, carried from g6) |
| F-G7-02 | INFO | Merge guard debt-ruling novelty is decided on the citation text; the independent review remains the substantive check (carried from g6) |
| F-G7-03 | INFO | Three public plugin helpers take no provenance parameter; no caller in the repository |
| F-G7-04 | INFO | Three commit subjects do not describe the product change they carry |

Evidence and the mandatory condition of each are in the findings JSON. BLOCKER 0, CRITICAL 0, MAJOR 0, MINOR 0, INFO 4.

## 9. Verified and inferred

Read or run by the auditor at G2C: the held-path diff, the loader and admission code named in section 4, the caller searches, the matrix and the activation verifier. Inferred from reading, not executed: the provenance behaviour of section 4 and the gate alignment of section 6. Not verified: CI results, the targeted product tests of the delta, and F-G7-02 beyond the unchanged file set.

## 10. Limits

- `process_enforced` assurance level; commits carry no session ids, so which session produced which commit cannot be verified from the repository.
- This round sets no ARCH-FREEZE ladder rung (R/FCS/M3) and activates nothing; it writes no Operator decision. No Operator decision on the activation of this round existed at audit time.
- G2 pinned by the delegate under OD-AF-51 (record OD-AF-58), not ratified by the Operator.
