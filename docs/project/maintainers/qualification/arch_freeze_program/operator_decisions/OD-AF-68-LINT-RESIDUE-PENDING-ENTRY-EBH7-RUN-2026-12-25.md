# DECISION - OD-AF-68 (AFS-W7-05) lint residue, one known-pending entry, EBH-7 L3 run

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-68-LINT-RESIDUE-PENDING-ENTRY-EBH7-RUN-2026-12-25 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | The Operator's reply 2026-12-25T12:32:22.377Z in the orchestrator's chat to the orchestrator's question (ESCALATION: scope-cost) naming three decisions with a recommendation. Both verbatim below. |
| **Date** | 2026-12-25 |
| **Transcribed by** | AFS-W7-05-P214 recorder, on the orchestrator's instruction, from the text file the orchestrator supplied; the recorder checked the reply, its timestamp and the question against the orchestrator's session log. |

## Status

decided by the delegate; accepted by the Operator on 2026-12-25 (OD-AF-69) ([record](./OD-AF-69-OPERATOR-ACCEPTANCE-OD-AF-65-68-2026-12-25.md)). The delegate took it first, by the recommended option on the Operator's direct reply to the question naming these three decisions; that reply, described below, was not the Operator's signature. Publication of this record is not evidence.

## Question

The orchestrator's words, not the Operator's (Polish, verbatim):

```text
- **Decyzja 1:** przyjąć pozostałość lintera z RESIDUE_LIST.md jako część delty G2 `4b391807e5`.
- **Decyzja 2:** dopisać jedną pozycję do listy znanych wyjątków testu świeżości dla przemianowanego modułu redrive.
- **Decyzja 3:** zatwierdzić przebieg EBH-7 L3 po ostatniej zmianie drzewa.

Rekomenduję „tak” dla wszystkich trzech. Odmowa decyzji 1 oznacza cofnięcie tych zmian: nowy kandydat, nowe pełne CI i nowe przypięcie.

Czy zatwierdzasz decyzje 1, 2 i 3?
```

In the chat `RESIDUE_LIST.md` was a link to the orchestrator's copy of the list; the link markup is not repeated here.

## Operator's words

The reply, 2026-12-25T12:32:22.377Z (Polish, verbatim):

```text
prowadź autonomicznie i nie pytaj mnie !!!!!!!!!
```

## How this is recorded

This is the orchestrator's reading. The reply is not the word "yes" and is not recorded as the Operator's signature. It is the Operator's direct reply to a question naming exactly these three decisions with a stated recommendation, and it tells the orchestrator to proceed without asking. The orchestrator therefore takes the three decisions by the recommended option as delegate decisions on the Operator's direct instruction.

They cover exactly these three items and nothing else: no PASS, no pin, no verdict, no other SHA, no ENTRY, no CLOSED, no general delegation (PR 2319 is not ratified). The Operator's own act on the pull request (the guard-reserved merge, if the guard reserves it) remains the Operator's.

## Decided

1. The residue listed in the [appendix](./OD-AF-68-APPENDIX-RESIDUE-LIST-2026-12-25.md) is accepted as part of the G2 delta `f8085e40f474460bf00fa8cc0357d539f4cecd53..4b391807e539938e657ce26c9d7db6d03ec3a296`, with the limits the list states.
2. One entry is added to `KNOWN_PENDING_RP4_UNROWED_PATHS` in `tests/qualification/roadmap_replay_x/test_roadmap_replay_x_row_head_freshness.py`: `intergrax/contracts/external_operation_redrive_trusted_effect_contracts.py`, the old name of the module renamed by `e9e59974f2`, by the precedent already in that constant.
3. The EBH-7 L3 run at the final tree is approved, to be run after the last tree change. No result is claimed.

## Grounds

- Decision 1: the commit gate (ruff on whole staged files) forces the autofix and format changes; the A1 part of the list (855 hunks in 123 files) is byte-equal to what `ruff check --fix` and `ruff format` produce from the old content; the full CI run 51765087959 is green at the candidate `4b391807e5`. The A2 part (78 candidate hand lint repairs in 37 files) is not byte-equal to ruff output and was not read one by one; the 25 added `noqa` comments are exemptions, not ruff output.
- Decision 2: the freshness gate reads history without rename detection, so the old name counts as a changed path; the scoped gate detects renames and rejects a row for it.
- Decision 3: a re-record of the EBH-7 pin needs a full L3 run on the final tree.

## Limits

- The list is an enumeration, not a review: a hand change that repairs no finding and is not lint-driven cannot be found mechanically; added, deleted and non-Python files are not classified. The other limits are in the appendix.
- No check or guard is bypassed by this record, and no independent review verdict is overridden.
- Open, not passed: the red qualification results, the unrowed paths of the row head freshness gate, the ledger rows due after the last tree change, the EBH-7 L3 run and the RB-2 round g8.
- This record does not change the delivery specification.
