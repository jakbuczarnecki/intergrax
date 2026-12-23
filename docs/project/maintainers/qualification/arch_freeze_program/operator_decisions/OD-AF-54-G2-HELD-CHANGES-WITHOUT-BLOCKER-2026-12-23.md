# DECISION - OD-AF-54 (AFS-W7-05) held changes of the G2 delta that repair no blocker

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-54-G2-HELD-CHANGES-WITHOUT-BLOCKER-2026-12-23 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (held-path delta of the new G2; specification section 1.8a rule 3) |
| **Basis** | Decision source: Operator chat, 2026-12-23T19:32:23.720Z. Question and answer (Polish, verbatim) under **Question** and **Answer**. |
| **Date** | 2026-12-23, Operator chat |
| **Transcribed by** | AFS-W7-05-P37 pin delegate, on the orchestrator's instruction. The delegate compared the answer, the question and the variant text with the orchestrator session log, where the answer is a message of human origin at the timestamp above: identical. |

## Status

RATIFIED (acceptance of the listed held changes only): Operator chat decision 2026-12-23T19:32:23.720Z, answer verbatim as quoted under **Answer**. Publication of this record is not evidence.

## Question

End of the escalation message of 2026-12-23 (Polish, verbatim):

> Akceptujesz wariant A (te zmiany jako część delty nowego G2)?

Variant A in that message (Polish, verbatim):

> akceptujesz te zmiany jako część delty nowego G2. Kandydat się nie zmienia, zero dodatkowych przebiegów; przypięcie zaraz po zielonym CI.

The message listed the changes in four groups as 14 paths and 3 further hunks.

## Answer

Polish, verbatim:

> Zatwierdzam wariant A. Akceptuję wskazane 14 ścieżek i 3 dodatkowe fragmenty zmian jako część delty nowego G2. Jest to zgoda ograniczona do przedstawionej listy, bez rozszerzania zakresu. Nie wycofuj tych zmian, nie uruchamiaj dodatkowych przebiegów wyłącznie z powodu tej decyzji. Po uzyskaniu wymaganych zielonych wyników przypnij G2 i kontynuuj roadmapę zgodnie z OD-AF-51 i OD-AF-53.

## Scope

The listed held changes only. The decision ratifies no SHA, no pin and no PASS, and it is not OD-AF-12, ENTRY or CLOSED. Commits are those that changed the path after the previous G2 `a07699795568a1778e1e7a49528eaccc4d3ee721`.

## The 14 paths

### Governance tooling

New and extended tooling for AFS-W7-21 and AFS-W7-23: FRZ counters, ladder check and the status vocabulary of the plan traceability validator.

- `scripts/governance/arch_freeze_counters.py` (`02590d40a9`)
- `scripts/governance/arch_freeze_ladder_check.py` (`02590d40a9`)
- `scripts/governance/verify_arch_freeze_plan_traceability.py` (`02590d40a9`)

### Hook coverage declaration

The coverage table declares `BEFORE_LLM_INFERENCE` as `NOT_WIRED` (it has no call site), with one comment and a `StrEnum` change.

- `intergrax/runtime/hooks/parity.py` (`db0e0139f4`)

### Documentation of the applications

Documentation only: serving claims for the Legal, Research and Local Workspace hosts are removed or replaced by the recorded limitation, and the Research run example gains the required identity fields.

- `applications/USAGE.md` (`d7cddf98da`, `8600a0faf0`, `912dd14fa1`)
- `applications/legal_application/host/README.md` (`d7cddf98da`)
- `applications/local_workspace_application/README.md` (`d7cddf98da`, `8600a0faf0`, `912dd14fa1`)
- `applications/local_workspace_application/docs/BUILD_AND_DEPLOY.md` (`d7cddf98da`)
- `applications/local_workspace_application/docs/README.md` (`d7cddf98da`)
- `applications/local_workspace_application/docs/product/QUICKSTART.md` (`d7cddf98da`)
- `applications/local_workspace_application/docs/product/USER_JOURNEY.md` (`d7cddf98da`)
- `applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md` (`d7cddf98da`)
- `applications/research_application/README.md` (`d2f7145207`, `d7cddf98da`, `8600a0faf0`, `912dd14fa1`)
- `applications/research_application/docs/BUILD_AND_DEPLOY.md` (`d7cddf98da`)

## The 3 further hunks on paths that also carry a blocker repair or a covered change

- `applications/legal_application/README.md` (`d7cddf98da`, `8600a0faf0`, `912dd14fa1`): documentation text about the host that does not serve.
- `applications/legal_application/docs/BUILD_AND_DEPLOY.md` (`d7cddf98da`): documentation text about the host that does not serve.
- `intergrax/runtime/architecture/retrieval_security_wiring.py` (`912dd14fa1`): one comment recording the limitation of OD-AF-49 ruling 1; no behaviour.

## Not decided here

Any SHA, any pin, any PASS claim, any qualification status, OD-AF-12, ENTRY, CLOSED.
