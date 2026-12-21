# Security Architecture

| Field | Value |
| --- | --- |
| **Document ID** | ARCH-SECURITY-01 |
| **Kind** | Architecture owner document (pair: satellite `PDC-D6-SEC-SAT-01`) |
| **Requirements** | FRZ-SEC-07 (security claim bounded by an explicit threat model and evidence), FRZ-DOC-02 (documentation reconciled with the security owner chain) |
| **Ruling** | `OD-AF-28` R13: designate this document plus the satellite as the security architecture pair; close the not-established items as named bounded limitations |
| **Satellite** | [SECURITY_ARCHITECTURE_D1_D8.md](../maintainers/architecture/satellites/SECURITY_ARCHITECTURE_D1_D8.md) (D1-D8 surface coverage, controls, encryption and residency responsibility matrix) |
| **Authority** | None new. This page records the security owner chain and the bounded limitations of the security claim. Where it differs from an owner document listed in section 2, the owner document wins. It states no qualification status and marks no requirement PASS. |

## 1. Purpose

One entry point for the security architecture of the platform: which document owns which security concern, and which statements the security claim does not make. The per-domain responsibility matrix (D1-D8) lives in the satellite; this document does not repeat it.

## 2. Owner chain

| Concern | Owner document |
| --- | --- |
| Runtime security hardening decision (PDC-D6) | [ADR-PDC-06](../maintainers/architecture/ADR_PDC_06_RUNTIME_SECURITY_HARDENING.md) |
| Execution engine trust boundaries, principals, authority, tenant isolation, child execution, tool authorization, retry and recovery | [EXECUTION_ENGINE_SECURITY_BOUNDARY_AND_THREAT_MODEL](../maintainers/architecture/EXECUTION_ENGINE_SECURITY_BOUNDARY_AND_THREAT_MODEL.md) |
| Governance plane, root admission, side effects, human review | [GOVERNED_EXECUTION](GOVERNED_EXECUTION.md) |
| Purpose-scoped credential brokering (`CredentialRef`, `ScopedCredentialBroker`, secrets store) | [INTEGRATIONS](INTEGRATIONS.md) |
| Physical sandbox and network egress qualification scope | [ADR_AW_7C_PROVIDER_NEUTRAL_PHYSICAL_SANDBOX_QUALIFICATION_BOUNDARY](../maintainers/architecture/ADR_AW_7C_PROVIDER_NEUTRAL_PHYSICAL_SANDBOX_QUALIFICATION_BOUNDARY.md) |
| Execution identity | [EXECUTION_IDENTITY_AUTHORITY_MODEL](../maintainers/architecture/EXECUTION_IDENTITY_AUTHORITY_MODEL.md) |
| D1-D8 responsibility matrix, encryption and residency responsibility | satellite [SECURITY_ARCHITECTURE_D1_D8](../maintainers/architecture/satellites/SECURITY_ARCHITECTURE_D1_D8.md) |
| Why the security material is an owner document plus a satellite rather than per-domain pairs | [PDC-P3-D03](../maintainers/qualification/platform_domain_completeness/PDC_ARCHITECTURE_DECISIONS.md) |

## 3. Scoped evidence the claim rests on

The reference Linux substrate evidence is scoped to the explicit threat model of AW-7C-P0-3B-PHYSQ (evidence anchor `deaafee1a7612824bbe06dd7f0d403c3e490124b`). Within that scope the following is established: reference Linux isolation and egress enforcement; allowed, denied and redirect behavior; kernel attestation; cleanup. This is scoped capability evidence. It is not a global qualification statement.

## 4. Bounded limitations (named, not established)

Per `OD-AF-28` R13, the following are recorded as named bounded limitations of the security claim. They are outside what the security claim states; nothing in this repository establishes them.

| # | Limitation | Meaning |
| --- | --- | --- |
| L1 | SaaS provider correctness | The behavior of an external SaaS provider is not covered by the claim. |
| L2 | IAM | Identity and access management of a hosting environment is not covered. |
| L3 | Hostile kernel escape | Compromise of the host kernel from inside an isolated workload is not covered. |
| L4 | Public DNS rebinding and CDN | Egress control over public DNS rebinding and content-delivery networks is not covered. |
| L5 | Production provider guarantees | Guarantees of production sandbox providers (E2B, Modal, Daytona) are not covered; provider qualification is the `NOT_CLAIMED` exclusion X-2 (`OD-AF-18`). |

Further bounds that the owner documents already state and that this document only points to: the satellite section 6 "Remaining limits" (attested digest binding, strict-host composition roots, replication of the evidence store, hosts relying on removed fallbacks); live production-profile security evidence stays with `PROD-Q` (`OD-AF-27`).

## 5. Open items

- `IDENTITY_TRUST.md` exists as the audit `docs/audit_results/2026-08-18/IDENTITY_TRUST.md`; it is not a file under `docs/project/architecture/`. The hub documents under `docs/project/architecture/` link to the audit path and resolve; the plan documents under `docs/project/maintainers/plans/` were one directory level short and now point to it.
- `PDC-D5-R006` (safety evaluator kind via guardrail provider) maps to `FRZ-SEC-07` in `PDC_FRZ_COVERAGE_MATRIX.md`. The PDC matrix baseline label is ABSENT; `PDC_P7_D5_AUDIT_REPORT.md` records PASS with `GuardrailSafetyEvaluator` (`intergrax/eval/evaluators.py`), minor gaps F-D5-14. The mapping is documentation only; no matrix status cell changes here.
- No security row of the acceptance matrix changes status because of this document.
