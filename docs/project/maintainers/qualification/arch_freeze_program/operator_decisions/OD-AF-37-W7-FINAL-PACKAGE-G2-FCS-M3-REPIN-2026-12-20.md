# DECISION - OD-AF-37 (AFS-W7-05) final fix package before the M3'''' code freeze, G2 re-pin and proposed FCS/M3'''' ladder

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-37-W7-FINAL-PACKAGE-G2-FCS-M3-REPIN-2026-12-20 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (last code change before the executable code is frozen) |
| **Basis** | Decision source: Operator chat order on 2026-12-20, verbatim (Polish): "Zidentyfikuj i usuń niespójność pinów igx-autonomy ... przygotuj jeden ostateczny pakiet niezbędnych napraw. Zweryfikuj pełny checkpoint §1.8, warunek N2 dotyczący G2 i R oraz zgodność wszystkich SHA certyfikacyjnych. Następnie zamroź kod wykonawczy". Precedents: [`OD-AF-36-PLG07-R22-REGISTRY-CLOSURE-2026-12-20.md`](./OD-AF-36-PLG07-R22-REGISTRY-CLOSURE-2026-12-20.md) and [`OD-AF-36-ADDENDUM-G2-SQUASH-CORRECTION-2026-12-20.md`](./OD-AF-36-ADDENDUM-G2-SQUASH-CORRECTION-2026-12-20.md). |
| **Date** | 2026-12-20 |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

PENDING OPERATOR RATIFICATION (G2 re-pin and FCS/M3''''). Publication of this record is not evidence.

## Scope: the five fixes of this package

- Layout slugs: `neptune`, `orientdb` and `arangodb` are named in the provider layout as `graph_store` (regression of #2244: the full preset no longer bootstrapped); a test bootstraps the full preset under the enforced registration policy.
- trace_x anchors: the two `runtime_config_bridge.py` composition sites are anchored on their calls instead of bare line numbers.
- Replay-X dispositions: one module (`_afs_w7_prod_delta.py`) rows every product path changed since the re-pin base without a scoped disposition, each with its PR or commit and reason.
- PDC impact map: eleven PDC-touched modules map to existing checks; the shipped SSOT is regenerated.
- r7 test: the scenario authority refusal is asserted under STRICT + PRODUCT (where the product still refuses, per #1698) and the LAB contract of #1698 is pinned in a second test.

## G2 re-pin

**G2 = `747f8e4698afb678125fee0f61e5972cd27542a3`** now, the last held-path commit of this branch (previous G2 = `e8356313cd0abf0f3a9612a7b4e8de94e3ac814b`). After the squash merge a squash-correction PR re-pins G2 to the squash commit S (OD-AF-36 addendum precedent).

Proposed ladder: G2 = FCS = M3'''' = S; R = the docs-only squash-correction commit, with RB-2 phase 2 re-established so that `git diff G2 R` is docs only (N2 / I-3).

## Conditions

- FCS / M3'''' status: PENDING OPERATOR RATIFICATION.
- M3'''' is met only after the section 1.8 checkpoint at S (governance-fast push run and ci full at S) and the M3 qualification runs are green with known-red = ENV/OUT only.
- Acceptance criteria are unchanged.

## Not decided here

ENTRY, CLOSED, any PASS claim and any qualification status.
