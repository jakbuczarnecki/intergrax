# T-IGX-051-G — T-AF2-RW-TYP (frozen contract typ ratchet, OD-AF-11)

## Scope

Train node **T-AF2-RW-TYP**, ticket **T-IGX-051-G** per `MEP-AF2_v2.1.md` W3 table (`SCOPE`, `PT-WA`, `T-AF2-TYP-MEASURE`, `OD-AF-11`; PROD).

Implement **OD-AF-11** (DECIDED): **ratchet on frozen contract surfaces** `intergrax/contracts/**/*.py` (446 modules @ pin per `typ_measure.md`), not a mass deletion campaign on `Any` or `object` annotations.

**Operator decision (quote, `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` row OD-AF-11):** *Ratchet on the frozen contract surfaces.* TYP-01/03 remediated per DP-36. TYP-02/04/05 get a ratchet gate that fails on any new `Any`/`object` in a frozen contract surface, plus a reduction target for TYP-05. Owner: **T-AF2-RW-TYP (T-IGX-051-G)**.

**MEP acceptance (row T-AF2-RW-TYP):** *ratchet gate fails on a new `Any` in a frozen contract* (plan extends to `object` per OD-AF-11).

**Measurement @ pin** (`typ_measure.md`, cited): Any **164** / object **352** (mechanical scan); OD-AF-11 packet baseline **138** / **357**; reflection getattr **11**, setattr **0**, hasattr **3**; TYP-05 not run; tracked `typ_ratchet_baseline.v1.json` **0** paths. The operator chooses the authoritative Any/object baseline before implementation (plan §4).

Canonical plan: `governance/tickets/plans/PLAN_T-IGX-051-G.md`.

## Plan digest

Plan digest: 4c27504959663521468b52eb91a13c5821c70c26620014a8ecf9028c7aa62dfa

## Approved

Approved: operator @ 2026-12-04T10:34:31+01:00

Approved digest: 4c27504959663521468b52eb91a13c5821c70c26620014a8ecf9028c7aa62dfa

Operator words (verbatim): "Tak, wg rekomendacji" (2026-12-04T10:34:31+01:00).

Approval source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 2, row C3 T-IGX-051-G (tracked copy of the session record): the Operator's reply to `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_PACKET_P1C_2026-12-04.md` and to the question "Czy przyjmujesz pakiet P-1c i eskalacje wg rekomendacji?", whose recommendation for this digest is APPROVE. Recorded by relay by ARCH-FREEZE task L-03; the writer did not see the Operator chat. The digest was recomputed with `scripts/governance/plan_digest.py` and equals the decision record.

Scope of this approval: plan amendment A1 (section 7, FRZ-TYP-05 OP-B red-first). The TYP-05 target is the ratchet (decision record, row P-1b TYP-05 target). Not covered: the counts measured at the implementation pin (Any/object baseline and TYP-05) come back to the Operator for confirmation (row P-1b, Q-TYP05-02).

Superseded approval (digest d4e9005e793e3c429839580bc305400fc2d8dd299c46d2e9336b0ef37c7b7e3d): operator-delegate @ 2026-11-24T18:15:00+01:00; delegation `docs/project/maintainers/qualification/arch_freeze_program/continuation/OPERATOR_DECISIONS_AUTONOMY.md@0889a64bf93003548b73e3e282b09e3bc0be20b8`; delegate session package-c-publication.

## Test contract

After plan approval:

- **Ratchet negative:** a deliberate new `Any` or `object` annotation in a file under `intergrax/contracts/**/*.py` causes the frozen-contract ratchet gate / pytest to **FAIL** (`NT-RW-TYP-RATCHET-ANY`, `NT-RW-TYP-RATCHET-OBJECT`).
- **Steady state @ baseline:** with no new annotations, ratchet passes at the operator-approved baseline counts (see plan §4 — not reconciled in this prep pack).
- **TYP-05:** when `measure_typ05.py` is promoted to a tracked path, gate enforces no new string-key lookup tables beyond baseline (5 @ train per `T-IGX-043-H` citation in `typ_measure.md`) unless plan amendment lists an allowed delta.
- **Reflection metrics:** no increase in getattr/setattr/hasattr counts on frozen surface (OD-AF-11 TYP-04).
- Serialize after the last concurrent editor of `intergrax/contracts/**` (RW-TYP merge rule in sibling plans).

Commands and paths are only in the promoted plan §7; this ticket does not run pytest until implementation starts.

## Out of scope

- Repo-wide `intergrax/` typing cleanup (3348 `Any` outside freeze — OD-AF-11 explicitly out of freeze scope).
- Mass removal of existing `Any`/`object` to chase mechanical vs packet count drift without operator baseline ruling.
- RW-GATES promotion / NOT_COMPOSED work (`T-IGX-051-F`).
- Dependency upgrades or `uv.lock` changes (`T-IGX-051-H` disposition: no upgrade this wave).
- FRZ promotion, G6 PASS, merge authority.

## Lifecycle state

in_progress
## AF-W3-FUNCTIONAL-DELIVERY-07 TYP qualification (2026-11-29)

Ratchet pytest quartet 8/8 PASS; check_frozen_contract_typ_ratchet.py TYP_RATCHET_PASS. Baselines not raised. QUALIFIED_EXISTING_IMPLEMENTATION; FRZ-TYP-05 OP-B EVIDENCE_MISSING.
