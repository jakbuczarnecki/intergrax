# Adaptive Harness: authority acts at W7-PIN (W2-09, W3-05, W5-06, W6-07; LAB scope)

Specification: [`ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`](../delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md) (AHS-W2-09, AHS-W3-05, AHS-W5-06, AHS-W6-07; contract C-DEC; evidence V-DEC).

This record edits no register, roadmap status, specification or qualification report, and it turns no reviewer verdict into PASS.

## Authority, date, binding

- **Date:** 2027-01-02.
- **Binding SHA (W7-PIN):** `2fb8de3c775a372f31faec3584a3dd2d4da04e72`, the merge of pull request 2462 on `development`.
- **Who decided:** the campaign orchestrator session `local_735061ad-3ee7-45fb-8032-bd44364bc6b1`, under the Operator's delegation of 2026-12-27. The Operator wrote in chat, verbatim in Polish: "daję zgodę - prowadź autonomicznie roadmapę do końca bez zadawania mi pytań". English rendering: "I give consent - run the roadmap autonomously to the end without asking me questions".
- **This is not a new Operator acceptance.** The Operator was not asked about these acts. The Operator's own acceptance was given on 2026-12-26 and is bound to `8fb79b51f5b16b7196dc2535acaa848036e61152` ([`AHE_CONSOLIDATED_GATE_DECISION_RECORD.md`](AHE_CONSOLIDATED_GATE_DECISION_RECORD.md), the "decision record"). This record carries that acceptance to W7-PIN. The Operator may revoke it.
- **Scope:** unchanged. LAB scope only, no production activation, nothing here is a STRICT or PRODUCT qualification.
- **Basis:** [`AHE_GATE_EQUIVALENCE_INDEPENDENT_REVIEW.md`](AHE_GATE_EQUIVALENCE_INDEPENDENT_REVIEW.md) (SHA-256 `bf060a028c8bfe009caf1c1767432bb747281961975e4d1ab2f573e6d88c8c6b`, the "review") and [`AHE_GATE_EQUIVALENCE_RECORD.md`](AHE_GATE_EQUIVALENCE_RECORD.md). The review does not judge whether the delegation is wide enough to cover gate acceptance (its section 3.2); this record rests on the orchestrator's reading that it does.

## What was before the decision

- The golden pass floor of the W7 search is 0.0, in the LAB host only; production, shadow evidence and promotion refuse a floor below 1.0.
- Review finding 3.3 (MINOR, open): regression tolerances are not refused in production mode. It must be fixed, or accepted by the authority, before any production activation. These acts do not accept it for that purpose.
- The later data authorization (destructive store operations need an issued authorization) partly outdates the accepted limit of the decision record "store operations take no caller identity". It is no barrier against hostile code in the same process.
- The boundary allow-list: four qualification scripts are exempted, as whole files, from the ADAS consumer boundary test. The repair is not settled by these acts.
- The W7 lab host runs with `production_mode=False` and without W3 validation (protocol [`AHS_W7_01_MEASUREMENT_PROTOCOL.md`](ahe_w7/AHS_W7_01_MEASUREMENT_PROTOCOL.md), section 5.1a).

## Acts

Each act says that the acceptance stands at W7-PIN. Verdicts, options and consequences are those of the decision record; none is changed.

| Item | What stands at `2fb8de3c775a372f31faec3584a3dd2d4da04e72` | Verdict |
|---|---|---|
| W2-09 | The decisions D-W2-1..9 as recorded, with their residuals, open findings and deferrals. No ADAS phase is closed by W2 alone | W2-CERT PASS_WITH_FINDINGS (LAB) |
| W3-05 | AHE-G3 and the formal acceptance of AHE-W3-01..04, with review finding 3.3 added | PASS_WITH_FINDINGS (LAB) |
| W5-06 | AHE-G4 with deviation A, and the formal acceptance of the ten packages named in the decision record | **FAIL** (W4-04 reading `no_effect_shown`) |
| W6-07 | AHE-G5, the formal acceptance of AHE-W6-01..06, and with it the W6-06 isolation acceptance | PASS_WITH_FINDINGS (LAB) |

**W5-06 and deviation A.** The AHE-G4 verdict stays `FAIL` (`no_effect_shown`). Deviation A applies to AHS-W4-04 at that gate only. It is not a precedent for W7 or any later measurement.

**W6-06 isolation.** It covers the LAB composition only. It is not a production isolation claim and not a closure of AHI-ADAS-90.

## Boundary test at W7-PIN

Criterion W6-01 names the consumer boundary test `tests/unit/architecture/test_ahs_w8_adas_consumer_boundary.py`, which no pull request job selects (review sections 1 and 4).

**Boundary test at W7-PIN: 11 passed.** Run by the campaign orchestrator on 2027-01-02 in a clean checkout whose HEAD is `2fb8de3c775a372f31faec3584a3dd2d4da04e72`: `pytest tests/unit/architecture/test_ahs_w8_adas_consumer_boundary.py`. In the same checkout: the W7 campaign, repairs and tooling tests, 116 passed; the W7 LAB host path test, 46 passed, 1 warning; the blind control, comparison tolerance and scenario dispatch tests, 32 passed. These results are recorded as the orchestrator reported them.

## What this does not decide

- Production activation.
- Any STRICT or PRODUCT qualification.
- AHI-ADAS-90 closure and AHE-G6.
- The W7 freeze, which is recorded in the protocol.
