# T-IGX-051-G — T-AF2-RW-TYP (frozen contract typ ratchet, OD-AF-11)

## Scope

Train node **T-AF2-RW-TYP**, ticket **T-IGX-051-G** per `MEP-AF2_v2.1.md` W3 table (`SCOPE`, `PT-WA`, `T-AF2-TYP-MEASURE`, `OD-AF-11`; PROD).

Implement **OD-AF-11** (DECIDED): **ratchet on frozen contract surfaces** `intergrax/contracts/**/*.py` (446 modules @ pin per `typ_measure.md`), not a mass deletion campaign on `Any` or `object` annotations.

**Operator decision (quote, `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` row OD-AF-11):** *Ratchet on the frozen contract surfaces.* TYP-01/03 remediated per DP-36. TYP-02/04/05 get a ratchet gate that fails on any new `Any`/`object` in a frozen contract surface, plus a reduction target for TYP-05. Owner: **T-AF2-RW-TYP (T-IGX-051-G)**.

**MEP acceptance (row T-AF2-RW-TYP):** *ratchet gate fails on a new `Any` in a frozen contract* (plan extends to `object` per OD-AF-11).

**Measurement @ pin** (`typ_measure.md`, cited): Any **164** / object **352** (mechanical scan); OD-AF-11 packet baseline **138** / **357**; reflection getattr **11**, setattr **0**, hasattr **3**; TYP-05 not run; tracked `typ_ratchet_baseline.v1.json` **0** paths. The operator chooses the authoritative Any/object baseline before implementation (plan §4).

Canonical plan: `governance/tickets/plans/PLAN_T-IGX-051-G.md`.

## Plan digest

Plan digest: f1f620d5063ea45e8d7e041b08084c941a6e66ff6b5b27eda21329d2166fadad

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: 4c27504959663521468b52eb91a13c5821c70c26620014a8ecf9028c7aa62dfa

Annotation (2026-12-05): the digest above is the batch reference; it is superseded by the signed plan digest `d6c4e14ef1b598f12612c7172c1cd69ef21334596e70396dc1de54e08fdf5e26` (see the approval section).

The canonical plan file carries amendment A1. The counts measured at the implementation pin still return to the Operator (P-1b, Q-TYP05-02).

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-051-G, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-05T08:41:18+01:00
Delegation: docs/project/maintainers/qualification/arch_freeze_program/AF_STANDING_SIGNING_DELEGATION_RECORD.md@73e60377ed59bc31e909e74556509cd10c7c6556
Delegate session: local_ddcf54c3-0c4e-4547-8126-cd958d716ebf

Superseded approval (historical; ticket `Plan digest:` line before this signature was `d6c4e14ef1b598f12612c7172c1cd69ef21334596e70396dc1de54e08fdf5e26`): operator-delegate @ 2026-12-04T19:27:29+01:00 | Delegation: docs/project/maintainers/qualification/arch_freeze_program/AF_STANDING_SIGNING_DELEGATION_RECORD.md@73e60377ed59bc31e909e74556509cd10c7c6556 | Delegate session: local_2ab6fe88-c831-4fa5-a4fc-5fb2cd0d84b7

Superseded approval (historical; ticket `Plan digest:` line before this signature was `d4e9005e793e3c429839580bc305400fc2d8dd299c46d2e9336b0ef37c7b7e3d`): operator-delegate @ 2026-11-24T18:15:00+01:00 | Delegation: docs/project/maintainers/qualification/arch_freeze_program/continuation/OPERATOR_DECISIONS_AUTONOMY.md@0889a64bf93003548b73e3e282b09e3bc0be20b8 | Delegate session: package-c-publication

## Implementer session

Implementer session: local_8e5c3240-b1e5-401d-ad70-7262c1361fcf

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

## Operator decision note (not an approval)

Operator words (verbatim): "Tak, wg rekomendacji" (2026-12-04T10:34:31+01:00). Source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 2, row C3. Relayed record by ARCH-FREEZE task L-03. Plan digest the decision refers to: `4c27504959663521468b52eb91a13c5821c70c26620014a8ecf9028c7aa62dfa`.

This note signs nothing. The digest is unsigned until a signing delegate signs it in the strict grammar. The canonical plan file carries amendment A1 (section 7, FRZ-TYP-05 OP-B red-first); the approval block above does not cover it. The counts measured at the implementation pin come back to the Operator (row P-1b, Q-TYP05-02).

Annotation (2026-12-05): the statements of this note that the digest is unsigned and that amendment A1 is not covered are superseded by the signed plan digest `d6c4e14ef1b598f12612c7172c1cd69ef21334596e70396dc1de54e08fdf5e26` (see the approval section).

## Lifecycle state

in_progress
## AF-W3-FUNCTIONAL-DELIVERY-07 TYP qualification (2026-11-29)

Ratchet pytest quartet 8/8 PASS; check_frozen_contract_typ_ratchet.py TYP_RATCHET_PASS. Baselines not raised. QUALIFIED_EXISTING_IMPLEMENTATION; FRZ-TYP-05 OP-B EVIDENCE_MISSING.
