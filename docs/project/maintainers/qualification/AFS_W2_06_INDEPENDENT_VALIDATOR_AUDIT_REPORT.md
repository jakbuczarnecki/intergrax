# AFS-W2-06 - independent validator review report

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, block AFS-W2-06; contract C-AUD, verification class V-AUD, rule Q2.

Date: 2026-12-11.

## Audited SHA

`cc84bb6371a5a0179b82a474160f4652601fc2a7` (branch `afs-w2-06-delegation-refs`). This verdict applies to that commit only.

A first review was made at `9c8166c3e8381a1aafd907627dcc8a22505d89c9`. According to the branch reflog, two commits followed: the merge of `development` (`90a91d5b8aff0b1529187580295e84f3f4d30f17`) and the record commit `cc84bb637`. At the audited SHA, the 14 IIAC scripts under `scripts/governance/` have the same line counts as at the first review, and the number of `operator-delegate` approval lines in `governance/tickets/` is unchanged (176 in 169 files). I could not diff the commits.

## Scope and method

Static reading of code, tests and records. No command, test or validator was run.

- E04: manifest corpus and artifact verifiers, shared verifier code, known-draft allowlist, closure-regex lint.
- E05: manifest schema v2, strict default, delegation resolver, delegation-reference verifier, identity provenance, countersignature, role separation, activation gate companions, closure preflight use of the strict bindings.
- PT-E04, and the verifier change of PR #1549.
- The hardening record and the historical delegation residue record.

Not re-reviewed: the arch-freeze traceability validator, the G0 inventory tools, and AUD-ENF-2 (owned by AFS-W4-01).

## Verdict per item

| Item | Verdict | Basis and limit |
|---|---|---|
| E04 corpus and artifact verifiers | PASS | The artifact verifier defaults to the `final` profile; the legacy profile applies to unmarked historical manifests. Finding 4. |
| E05 schema v2 | PASS | Unknown schema marker or state fails; a final v2 manifest needs a PASS verdict, countersignature and provenance; the activation gate and the ENT-AUDIT-X closure preflight reject a draft. Findings 3, 7. |
| E05 strict default | PASS | Role separation is strict by default for v2. Findings 1, 4, 7. |
| E05 delegation resolver | PASS | The resolver requires an existing commit and path, ancestry, the stage name and a delegate other than the implementer. It does not prove who wrote the record, as its own description states. Finding 5. |
| E05 provenance | PASS | All three roles need distinct session UUIDs, matching manifest fields and distinct receipts. Findings 2, 3. |
| PT-E04 | PASS | Static review of the PT-E04 verifiers and presence of negative tests. The mutation checks listed in the PT-E04 plan were not executed. |
| PR #1549 and non-weakening | PASS | Nothing previously rejected is now accepted. Every parenthesised-only reference still produces an error under a more precise code; the annotation on a personal operator line only adds a finding. Existing negative case identifiers are retained and four are added. The delegation verifier is not listed in the activation gate's material governance paths. |
| Historical residue | Consistent, not executed | The static search found the tickets without an inline or adjacent reference inside the 28 listed rows, and rows 1-5 are the parenthesised cases. The real result of 28 errors is as recorded by the implementer. |

## Findings

All were found in code that predates PR #1549. None is a loosening introduced by this task. Format: severity, location, defect, failure scenario.

| No | Severity | Location | Defect | Failure scenario |
|---|---|---|---|---|
| 1 | Medium | `scripts/governance/iiac_common.py:118-133, 166-183`; used at `scripts/governance/verify_iiac_role_separation.py:161-175` | The auditor write-surface diff lacks `--no-renames`, `-z` and `core.quotePath=false`; `changed_paths_strict` in the same module has all three. | A file renamed out of a guarded prefix, or a changed file with a non-ASCII name (quoted by git), is not reported, so N-03 passes. No test for either case was found. |
| 7 | Low | `scripts/qualification/evol_x_closure_publication_preflight.py:1147, 2268` | Calls the gate companions without `_manifest_state_errors`; the file never reads `manifest_state`. | A v2 manifest left in `draft` skips countersignature, host receipt and session corpus checks and is not rejected for being a draft by this preflight. The ENT-AUDIT-X preflight received that check; this one did not. New in this report. |
| 2 | Low | `scripts/governance/iiac_common.py:210-220, 296-300`; `verify_iiac_role_separation.py:93-116` | Receipt paths are not normalised before duplicate detection. | One receipt holding all three UUIDs, cited as `r.md` and `./r.md`, counts as two receipts. |
| 3 | Low | `scripts/governance/verify_iiac_audit_manifest.py:73-92` | The commit holding the countersignature only has to exist. | A commit that is not in the branch history satisfies the countersignature locally. |
| 4 | Low | `scripts/governance/verify_iiac_manifest_corpus.py:122` | The corpus check applies the legacy profile to every valid manifest, including a final v2 one. | A v2 final manifest with a digest mismatch passes the corpus run with warnings only. The gate and a direct artifact run stay strict. |
| 5 | Low | `scripts/governance/verify_iiac_delegation_refs.py:209-211` | An `operator-delegate` approval line outside the grammar is skipped without a finding. | A malformed delegate line is never checked by this verifier. |
| 6 | Info, closed | Hardening record | It predated the residue wording and said no PT-E04 review existed. | Corrected at the audited SHA. |

Why PASS despite findings 1-5 and 7: the block asks for hardened validators, no weakening and a PASS review; it does not require a finding-free audit. Each gap needs a deliberately shaped input, none is introduced by this task, and the active-artefact checks present before this task are still present. Finding 1 should get an owner before AFS-W4-01; none of findings 1-5 and 7 has an owner task recorded.

## Not verified (no shell)

- Exit codes of all validators on the real corpus, including exactly 28 delegation errors and no other.
- Test and lint results. Those in the hardening record are implementer-reported and were not all run at the audited SHA; one symlink case was skipped on that host.
- Allowlist and manifest digests, commit ancestry, working tree state, and the content of the merge and record commits.
- That the findings reproduce at run time; they are derived from reading the code.

## Independence statement

I am the `igx-reviewer` sub-agent with agent id `a25c306818c1c52e2` (model `claude-sonnet-5-5`), a read-only session started by the orchestrator of this work. I wrote none of the audited change: no code, test, record or ticket. The "Independent validator review" section of the hardening record was transcribed by the implementer from my relayed first result, not written by me. Independence is that of a separate session and context; no claim of a different model family is made.

## Advisory limits

This is a static validator review. It is not a runtime replay, not a G6 pass, not a certification, not the AUD-ENF-2 audit and not an `igx_gov review-record` entry, so it does not replace the head-bound merge review. C-AUD also requires the verdict to be recorded in the audit register; I did not do that.

## Verdict

VERDICT: PASS

Signed: `a25c306818c1c52e2` (agent identifier, not a cryptographic signature), for SHA `cc84bb6371a5a0179b82a474160f4652601fc2a7`.
