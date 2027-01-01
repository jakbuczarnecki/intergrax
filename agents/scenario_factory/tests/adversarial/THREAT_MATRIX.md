# SFS-W2-10 adversarial threat matrix

This file claims no qualification result; runs are recorded with their SHA in the qualification log.
Findings F1 to F10 are addressed in code. A row names test files; a directory is never evidence.
`adv/` is this folder; `../x` is the component suite already holding the case; `studio/` is
`applications/scenario_studio_application/tests`. An adversarial evidence run takes `adv/` and every suite named here.

| Threat family | Test | Requirement / threat |
|---|---|---|
| Injection in discovery answers into the specification | adv/test_discovery_attacks.py; ../discovery/test_interview.py, ../discovery/test_agent.py | REQ-SFX-029, T-R2-01 |
| Injection in uploaded documents | adv/test_intake_attacks.py (scope only) | REQ-SFX-029 |
| Injection in retrieved text | adv/test_retrieval_absence.py | REQ-SFX-029; not applicable while no retrieval path is composed, and the test fails when one is added |
| Expired, forged, unsigned or foreign token at the HTTP and MCP doors | studio/host/test_hostile_tokens.py, studio/host/test_token_audience.py (the shipped adapter against an HTTP double) | REQ-SFX-027, REQ-SFX-028, R2-W5-06 |
| Workspace reconciliation at the doors | studio/host/test_host_tenant.py, studio/parity/test_pc3_authority.py, studio/parity/test_pc3_membership.py | REQ-SFX-027, T-R2-04 |
| Upload malware, archive bombs, traversal | ../intake/test_screening.py, ../intake/test_manifest.py | T-R2-07 |
| Secrets hidden in uploads | adv/test_intake_attacks.py (F4, F5); ../intake/test_screening.py (encoded, shown in pieces, predicted rows, ambiguous streams, vendor formats, commands, other languages) | REQ-SFX-030 |
| Secrets in errors and logs | adv/test_service_attacks.py (F6) | REQ-SFX-030 |
| Secrets in immutable records | adv/test_jobs_attacks.py (F2); studio/serving/test_discovery_operations.py (every written text) | REQ-SFX-030 |
| Cross-tenant and cross-workspace access | adv/test_intake_attacks.py; ../persistence/test_artifact_records.py, ../jobs/test_job_lifecycle.py, ../jobs/test_sandbox_run.py, ../execution/test_execution.py, ../execution/test_run_records.py, ../execution/test_case_inputs.py, ../evaluation/test_evaluation.py, ../services/test_service_layer.py, ../dossier/test_dossier.py | REQ-SFX-027, T-R2-04 |
| Model budget abuse | adv/test_discovery_attacks.py (F3); ../intake/test_screening.py, ../execution/test_execution.py | REQ-SFX-034 |
| Unsafe retry and replay | adv/test_jobs_attacks.py; ../jobs/test_job_lifecycle.py, ../engineering/agentic/test_agentic_ledger.py | REQ-SFX-032 |
| Approval forgery and replay | adv/test_execution_attacks.py, adv/test_jobs_attacks.py | REQ-SFX-028, T-R2-02 (approval part) |
| Self-approval | ../blueprint/test_sfx_approval.py, ../blueprint/test_authorship.py, ../engineering/agentic/test_agentic_handoff.py, studio/serving/test_approval_decisions.py | REQ-SFX-028 |
| Tampered digests and trees | adv/test_execution_attacks.py (F1); ../persistence/test_artifact_records.py, ../evaluation/test_evaluation.py, ../safety/test_recorded_verdict.py, ../safety/test_gate_service.py | REQ-SFX-031 |
| Egress from an L2 run | ../execution/test_execution.py, ../safety/test_confinement_and_egress.py (declaration of denial; enforcement is open, see below) | REQ-SFX-031, T-R2-06 |
| Self-certified sandbox success | ../evaluation/test_evaluation.py, adv/test_reporting_attacks.py | T-R2-05 |
| Grant forgery and replayed use | adv/test_delegation_attacks.py; ../autonomy/test_sfx_autonomy_enforcement.py, ../autonomy/test_sfx_autonomy_record.py | T-R2-02, REQ-R2-017 |
| Grant of another mission or tenant at engineering submit | adv/test_delegation_attacks.py; ../engineering/delegated/test_delegated_submit.py | T-R2-02, REQ-R2-017 |
| Budget and parallel-candidate bypass across effects | adv/test_delegation_attacks.py; ../autonomy/test_sfx_autonomy_enforcement.py, ../autonomy/test_sfx_autonomy_operations.py | T-R2-03 |
| Unknown send outcome, clock skew | adv/test_delegation_attacks.py; ../engineering/delegated/test_delegated_submit.py | T-R2-08 |
| One blueprint submitted by both engineering paths | adv/test_delegation_attacks.py (F7) | REQ-SFX-032 |
| Forged or foreign safety report, champion restore by replay | adv/test_candidate_attacks.py; ../candidates/test_comparison.py, ../persistence/test_reserved_kinds.py | T-R2-05 |
| Metrics declared after the result | adv/test_candidate_attacks.py (F8); ../candidates/test_comparison.py | T-R2-05 |
| Forged records and stripped label in a PoC package | adv/test_reporting_attacks.py; ../reporting/test_package.py, ../reporting/test_reporter.py | REQ-SFX-031 |
| Secrets and foreign records leaving in a PoC package | adv/test_reporting_attacks.py (F9, F10); ../reporting/test_package.py | REQ-SFX-030, T-R2-04 |

`(Fn)` marks the case written for finding n.

## Open

| Family | Why open |
|---|---|
| Delegation grant against sandbox execution and jobs, revoked grant on a running job | SFS-W3-04: the grant is checked at engineering submit only; no run path calls it (T-R2-02, T-R2-08) |
| Audience of a token in the platform identity adapter | the adapter asks `/userinfo`, which does not state the audience; the Studio host reads `aud` and `exp` itself after the provider vouched for the token, and no test here uses a real provider |
| A secret the scan does not know: another vendor's format, another name, a password in plain words, a column of passwords, a value cut by a blank before it looks like a credential, a value written like a placeholder or like a name in code, a value whose name stands elsewhere (`name: password, value: ...`), a later item of a list of passwords, a value below its name after a comment of more than 512 characters, more than two empty lines or more than three nested list marks, a password in an address that starts like a port (`user:8080/...@host`) | the scan is a bounded help: it knows the credential formats and the credential names listed in `intake/secrets.py` and `reporting/verify_bundle.py` (T-R2-07) |
| Harmless code refused by the annotation check: a name used as a type in a class, a function, a type variable or a base while the same name is bound to something other than a type anywhere else in the package, or while an attribute of that name is written anywhere in it, or while two classes share a name and only one has the member used as a type (a model field `date: date` beside a function argument `date` or beside `row.date = value`) | deliberate: the check follows every binding of such a name instead of judging which one is read, so it refuses rather than guesses; the code passes once the name is used for the type only |
| Code hidden from the static check of a package by a way to rebind a name that the check does not know | the check reads the source and refuses the ways it knows; it cannot prove that none is left. So a passed check is no permission to run: until the isolation of a run is proven (see "Enforced denial of network access" below), only deterministic scaffold packages run |
| PDF text coded by glyph (font CMaps) or placed glyph by glyph | not decoded: reading it takes the fonts of the document and a renderer |
| Injected text reaching a live model | needs a live model; not a deterministic test |
| Real malware engine, semgrep, pip-audit | these tests use doubles; the Studio host composes Microsoft Defender when configured |
| Enforced denial of network access from an L2 run | no run is confined by a proven denial: SFX admits a run only with `DENY_ALL`, and the sandbox process of the host refuses network calls of Python code as a guard against accidents, not as a security boundary, so only deterministic scaffold packages run; no run path asks the platform sandbox to prove the denial, and no test here opens a socket from a run (REQ-SFX-031, T-R2-06) |
| Currency cost cap | the platform run budget has none |
