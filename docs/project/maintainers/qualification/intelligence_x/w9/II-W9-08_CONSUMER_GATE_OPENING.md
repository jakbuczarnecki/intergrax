DRAFT - no result, no acceptance.

# II-W9-08: consumer gate opening

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (IIS-W9-08; 1.8b phase D). `Q/` = `docs/project/maintainers/qualification/intelligence_x/`.

## 1. Requirement and evidence

| Clause | Evidence that will prove it |
|---|---|
| Output: Operator or certifier gate record, AC-14 completion, W9-08 acceptance record | The three records |
| II-OPR-07, II-AC-14 | IIS-W9-10 independent component plus the gate record |
| Positive: AC-01..13 and the independent AC-14 component precede the decision; the gate record completes the rest | IIS-W9-09, -10, -11, -12 in that order, each with its SHA |
| Negative: reject self-dependency, missing mandatory evidence, unapproved gate, unrestricted production readiness claim | No record cites II-W9-08 or EXIT-W9 as its own prerequisite; scope text of section 3 |
| Acceptance: all mandatory rows met at the exact SHA; reviewer other than producer | AC record and review provenance |

Formal closure of W9 belongs to IIS-W9-13, not to this record.

## 2. Preconditions and order

IIS-W9-01..07, IIS-W9-09, IIS-W9-10, then IIS-W9-11 (decision), IIS-W9-12 (`GATE-INTELLIGENCE-CONSUME` record), then this record, then IIS-W9-13. These are decisions; no command performs them.

## 3. Consumer scope

Only after the gate record, and only at the certified SHA and scope it names, consumers may rely on:

- the goal consumption contract of `intergrax/applications/_shared/goal_consumer_adapter.py`: request, progress and outcome, typed refusals, and the revision compatibility matrix of `Q/w8/II-W8-07_CONSUMER_CONTRACT.md` section 2;
- the capabilities, workload families, load envelope and hosts that II-W9-01..06 accepted, and no others.

Remains closed:

- unrestricted production admission, live provider credentials and effects (PROD-Q and per-scenario admission);
- global FRZ promotion, and any status not named by a decision record;
- parity claims with external harness products;
- multi-host or distributed guarantees while DEC-07 is open;
- automatic submission by SFX; SFX and SEF-X keep their own gates and have not adopted the contract;
- every capability, metric or profile recorded as unmet, unproven or `unavailable`.

## 4. Results

| Field | Value |
|---|---|
| Certified candidate SHA | not measured |
| IIS-W9-09, -10, -11, -12 record references | not measured |
| Consumer scope granted | not measured |
| Decision; decider; date | not measured |
| AC-14 completion | not measured |

## 5. Who judges and stop rules

The Operator or authorized certifier. Missing mandatory evidence or an unmet row: no gate. A premature or wrong gate is withheld or revoked by an authorized decision; historical evidence is not rewritten. A change after certification needs a new delta certification before consumers adopt it.

## 6. Known limits

No host registers a consumer and no real oracle-backed adoption run exists; the reference adopters share one echo execution (`Q/w8/II-W8-07_CONSUMER_CONTRACT.md` sections 3 and 4). DEC-08 has no text beyond the package row.
