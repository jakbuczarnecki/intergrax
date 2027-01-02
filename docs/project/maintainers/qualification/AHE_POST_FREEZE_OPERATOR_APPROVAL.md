# Adaptive Harness publication: Operator approval of exception HPX-0001

Decision: [`OD-AHE-01`](arch_freeze_program/operator_decisions/OD-AHE-01-POST-FREEZE-EXCEPTION-2027-01-01.md) (Operator, 2027-01-01).

Scope: held-path exception `HPX-0001`, covering the 119 held paths listed in [`ARCHITECTURE_REOPEN_AHE.md`](ARCHITECTURE_REOPEN_AHE.md), "Per-path classification".

Conditions:

- Phase `POST_FREEZE` with one exception for those paths. `G2`, `M3`, `FCS` and `R` are unchanged; there is no re-freeze.
- No merge before an independent audit in a separate session has a positive result.
- The two EBH-7 executable-identity tests stay red until the next freeze.
- The phase applies to the whole repository; every other exception needs its own approval.
- Cost: the audit and at most one correction round; no full CI.
- No activation of adaptation in production.

This file is not a review. The independent review record of `HPX-0001` is a separate file and does not exist at the time of writing.
