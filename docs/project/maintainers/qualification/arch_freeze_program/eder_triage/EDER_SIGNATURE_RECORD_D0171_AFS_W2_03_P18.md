# EDER signature record D0171: Branch protection: accept the compensating control OPEN-BP-01 (D-0171)

Status: DECIDED BY THE OPERATOR IN CHAT (D-0171); EFFECTIVE ONLY BY THE OPERATOR'S OWN MERGE OF PR #1997. Operator's words, 2026-12-14 (English rendering by the recording session; the Polish original is in the session transcript): "I accept the compensating control OPEN-BP-01 under the current policy of a liberal development and a strict main." and, on the form: "Bring these decisions to formal completion. If they need my signature or an Operator-tier merge, prepare one collective PR." 

Effect: this record takes effect only by the Operator's own merge of PR #1997. The register rows of this record are changed only by that PR; until it is merged nothing here is applied. No signature line is filled in on the Operator's behalf. A refusal is possible: ask to drop the rows of this record from the PR, and they stay as they are.

Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a (AFS-W2-03-P18). Source: `EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md` (per-row verdicts at the checked tree, STILL TRUE AS RESIDUAL unless stated); every row below was re-read against the current register (all rows TRIAGED, none closed, none changed since the packet).

## What the Operator accepts, in plain words

Required status checks and pull request review are not enforced on development (the ruleset has only deletion and non_fast_forward). The Operator accepts, for development only, the compensating control OPEN-BP-01 (pre-push gates, documented CI jobs, OD-ENT-02 threat model) instead of live branch protection. The impact stays BLOCKS.

## Terms

- Resulting register state of every row: EXCEPTION_ACCEPTED (scoped: compensating control OPEN-BP-01 on development only; main stays strict and is not covered; impact BLOCKS unchanged; threat model DRAFT). Severity, FRZ impact, the independent-audit need and the existing closure and reopen conditions stay as they are (nothing is lowered or rewritten).
- Kind: accepted residual.
- Expiry: none; the acceptance lasts until a review trigger below fires.
- Compensating control: OPEN-BP-01: pre-push hooks and igx_gov ticket, documented CI jobs on development, verify_od_ent_02_compensating_control.py, auditor session, manifest and role-separation validators (OD_ENT_02_THREAT_MODEL.md, status DRAFT; ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:30).
- Review trigger: Required status checks are enabled on development (the row then closes), the compensating control degrades, or a direct push to development bypasses the gates.
- If the Operator refuses: The row stays DECISION_PENDING with impact BLOCKS; D-0779 stays dependent on it.

## Rows (1)

| Row | Residual (register title) | State now -> after | Why it is still true (evidence at the checked tree) | Impact / severity | Owner |
|---|---|---|---|---|---|
| <a id="eder-d-0171"></a>`EDER-D-0171` | Branch protection (CI enforcement) | TRIAGED (DECISION_PENDING) -> EXCEPTION_ACCEPTED | packet P10 section 2, checked 2026-12-13: branch protection API for development returns 404; ruleset 'Protect development' (id 26771061) holds only deletion and non_fast_forward, no required status checks, no required pull request; compensating control OD_ENT_02_THREAT_MODEL.md (DRAFT) and ARCH_FREEZE_OPERATOR_DECISION_REGISTER... | BLOCKS / INFO | OPERATOR (CONFIRMED) |

## Control check at the current tree (P27, 2026-12-14)

| Named control | Check | Result |
|---|---|---|
| `scripts/governance/verify_od_ent_02_compensating_control.py` | present; run in draft mode (`python -m scripts.governance.verify_od_ent_02_compensating_control`) | prints `PASS (package draft)`; the `--published` mode (published sub-manifest, accepting independent-audit record) and `--live-rulesets` were NOT run and are not claimed |
| `docs/project/maintainers/qualification/ent_audit_x/OD_ENT_02_THREAT_MODEL.md` | present | its header reads `Status: DRAFT - Session A package; Session D acceptance required.` It is a DRAFT and is NOT presented as approved |
| `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` line 30 (OD-ENT-02) | read | `COMPENSATING (was BLOCKED_EXTERNAL); live enforcement not in place`; the IIAC certifier rated the ENT closure `SUFFICIENT_COMPENSATING_SCOPED`, limitation OPEN-BP-01 carried |
| pre-push hooks | `.githooks/pre-push`, `.githooks/pre-push.ps1` tracked | present |
| documented CI jobs on development | `.github/workflows/enterprise-debt-register.yml` (`branches: [main, development]`), `unit-tests.yml` (`branches: [main, development]`) | present |

## Scope of this acceptance

- Scope: the branch `development` only, under the current policy of a liberal development and a strict `main`.
  `main` stays strict and this acceptance does NOT cover it: no compensating control is accepted in place of live
  branch protection on `main`.
- Impact stays BLOCKS (nothing is lowered). `needs_independent_audit` stays `yes`: this acceptance replaces no
  independent audit. The compensating control is not equivalent to live branch protection (the verifier says so too).
- The ruleset of `development` was last read on 2026-12-13 (packet P10, section 2): only deletion and
  non_fast_forward, no required status checks. That read is not repeated here (GitHub read is not part of this PR).


## Operator decision

This record has no signature line. The Operator's decision is quoted in the status above (D-0171). It takes effect only by the Operator's own merge of PR #1997 (Operator tier: the register edit to EXCEPTION_ACCEPTED is outside the agent allowlist of the merge guard). The register edit is `apply_eder_operator_decisions_p27.py`; the edit list is `EDER_REGISTER_EDITS_AFS_W2_03_P27.jsonl`.

## Identifier annex

| Row | Origin id | Entry id |
|---|---|---|
| `EDER-D-0171` | G3-0110 | OD-ENT-02 |
