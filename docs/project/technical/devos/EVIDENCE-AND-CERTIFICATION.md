# Evidence and certification (DCP)

## Ready for daily use vs certified

| Claim | Meaning |
|-------|---------|
| **Ready for operator/agent use** | W2–W7 technical baseline on `development`; `igx_gov doctor` green and the merge guard's required checks green on the PR (three for `development`); hooks documented. |
| **DCP program certified** | Requires independent G6 PASS + operator signoff; `global_certification.dcp_program_certified` stays **false** until then. |

Implementers MUST NOT set `g6_independent_audit_pass` or `dcp_program_certified` true. GOV-08 may read `ready_for_audit` while certification flags remain false.

## Delivery, verification, certification

| Category | Scope | When |
|----------|-------|------|
| A. Functional Delivery | implementing the functionality | every task |
| B. Functional Verification | tests, regression, code review, acceptance criteria | every task, as part of delivery |
| C. Formal Certification | independent qualification, G6, IIAC, audits, certification evidence | only when certification is the task's goal, a product requirement sets a formal qualification criterion, or a binding safety or qualification contract requires it |

B never turns into C on its own, and agent execution alone is no trigger for C. Applicable C requirements are never switched off or bypassed: a certification task still runs the full process (independent-quality-auditor role, G6, manifest flags below).

## Manifest flags

[`governance/GOVERNANCE-MANIFEST.yaml`](../../../../governance/GOVERNANCE-MANIFEST.yaml) keeps `global_certification.*` and phase `certification_ready: false` until external audit.

DCP implementation does **not** imply G6 PASS or FRZ closure.

## SHA ladder (delivery artifacts)

| Artifact | Integrity |
|----------|-----------|
| Mandate | `governance/mandates/M-NNN.yaml` read at `origin/development` (`mandate.py`); legacy tickets keep their recorded digest |
| Policy registry | `validate_policy_registry.py` + optional GOV-06 `TRUSTED_POLICY_PIN.yaml` (ADVISORY CI job) |
| Ticket checkpoint | Paste of `igx_gov ticket` stdout in ticket file |

Session diagnostics belong under `.tmp/` only (section "Session artifacts" of [`intergrax-core`](../../../../agent-env/rules/intergrax-core.md)).

Code review (C4) is category B evidence recorded in the ticket `## Review`; it is never category C. See
[INDEPENDENT-REVIEW-HANDOFF.md](./INDEPENDENT-REVIEW-HANDOFF.md). Architecture: [ARCHITECTURE.md](./ARCHITECTURE.md).

## Qualification

Program statuses remain authoritative in the qualification records the task cites — referenced, not modified, by DCP.
