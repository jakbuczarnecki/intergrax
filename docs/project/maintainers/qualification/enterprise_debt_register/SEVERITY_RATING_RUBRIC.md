# EDER severity rating rubric (EC-14, decision D2)

Authority: Operator decision EC-14 D2 of 2026-12-07 (register [`README.md`](README.md), section 11), applied under DP-02 (triage by owners, no mechanical ratings). This rubric rates severity only. It closes nothing, accepts no exception and changes no impact class.

## 1. Who rates

A session delegated for this purpose that does not implement fixes for the rows it rates. A session that has implemented, or is implementing, a fix for a row does not rate that row. A reviewer who is not the rating session checks a sample (section 5).

## 2. Scale

Rate the consequence if the item stays as it is, as shown by the row and its cited evidence at the current revision.

| Severity | The item, left as it is, ... |
|---|---|
| BLOCKER | breaks, or allows to break, a supported production path: loss or corruption of data, a cross-tenant or authorization bypass, secret exposure, or an unrecoverable execution; no accepted compensating control. |
| HIGH | allows one of the BLOCKER effects only under a stated condition, or leaves a mandatory control (isolation, authorization, durability, replay, audit) unenforced or unproven on a supported production path. |
| MEDIUM | gives wrong or unreliable behaviour with bounded effect or a workaround, or leaves a gate, test or certificate that others rely on able to pass while the claim is false. |
| LOW | is limited to maintainability, diagnostics, non-production paths or evidence completeness; no supported behaviour is at risk. |
| INFO | records a fact, decision or residual note with no action needed beyond keeping it accurate. |

`UNRATED` stays the correct value when the evidence does not support a rating.

## 3. Rules

- One row at a time. No rule that assigns a severity from `register_class`, `owner_ref`, impact class, `triage_priority`, title words or any other field alone, and no bulk default value.
- Open the cited evidence. If it cannot be opened or no longer matches the claim, leave `UNRATED` and say why.
- A rated row gets `severity`, `severity_source: "OWNER_RATED"` and one justification record (section 4). Nothing else changes except what `scripts/qualification/ec_register_triage.py` derives.
- Rows already rated (`AUDIT_FINDING`, `REGISTER_TOKEN`) are not re-rated.
- If the evidence suggests the impact class is wrong (including a possible `BLOCKS`), report it in the escalation list; do not change it.

## 4. Justification record

One JSON line per rated or deliberately unrated row in `severity_rating_log.jsonl` next to the register:

```json
{"reg_id": "EDER-...", "severity": "LOW", "justification": "what fails, on which path, why not one level higher", "evidence_checked": ["path@sha"], "rated_by": "session id", "rated_on": "YYYY-MM-DD"}
```

## 5. Review and escalation

- The reviewer checks, per rating batch, every `BLOCKER` and `HIGH` row plus a sample of at least 10% of the other rows (minimum 20, or all if fewer), chosen by the reviewer. A disagreement of two levels or more, or disagreements on more than one in ten sampled rows, sends the batch back.
- Every row that looks `BLOCKER` or `HIGH` goes to the Operator in one list (row id, title, proposed severity, one-line reason). The Operator confirms before the value is written; until then the row stays `UNRATED`.

## 6. Afterwards (decision D3)

No exception is accepted in bulk now. After rating, the Operator receives one list of `EXCEPTION_CANDIDATE` rows rated `INFO` or `LOW` with impact `NONE` and a reopen condition, for one collective acceptance decision. All other exception candidates are decided one by one.
