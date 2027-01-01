# © Artur Czarnecki. All rights reserved.

"""The conditions of the four SFX gates, one entry per condition of the delivery specification.

``signed`` marks a condition that a person must sign: a link alone does not meet it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Condition:
    condition_id: str
    text: str
    source: str
    signed: bool = False


def _c(condition_id: str, source: str, text: str, signed: bool = False) -> Condition:
    return Condition(condition_id, text, source, signed)


GATES: dict[str, tuple[Condition, ...]] = {
    "GATE-SFX-ENTRY": (
        _c("ENTRY-FREEZE", "SFS-W0-07", "ARCH-FREEZE is CLOSED"),
        _c("ENTRY-ADR", "SFS-W0-05; SFS-W0-07", "ADR-SFX-001..006 are Accepted (OD-SFX-06)", True),
        _c("ENTRY-OD05", "SFS-W0-06", "OD-SFX-05 is signed", True),
        _c("ENTRY-OD09", "SFS-W0-06", "OD-SFX-09 is signed", True),
        _c("ENTRY-OD14", "SFS-W0-06", "OD-SFX-14 is signed", True),
        _c("ENTRY-INVENTORY", "SFS-W0-02", "capability inventory pinned at FREEZE_CERTIFICATION_SHA", True),
        _c("ENTRY-GEN", "SFS-W0-03", "the GEN set is sealed"),
        _c("ENTRY-PF3", "SFS-W0-04", "PF-3 (IDE Toolkit v0 walkthrough, performer per OD-SFX-26) is settled", True),
        _c("ENTRY-PF4", "SFS-W0-03", "PF-4 (GEN custody) is settled"),
    ),
    "GATE-INTELLIGENCE-CONSUME": (
        _c("INT-RECORD", "SFS-W0-08", "a gate record of the Operator or the authorized certifier exists", True),
        _c("INT-DECISION", "SFS-W0-08", "the record names the decision", True),
        _c("INT-SHA", "SFS-W0-08", "the record names the certified candidate SHA", True),
        _c("INT-SCOPE", "SFS-W0-08", "the record names the consumer scope and it covers SFX consumption", True),
    ),
    "GATE-SEF-CONSUME": (
        _c("SEF-ADR", "SFS-W2-01", "ADR-SEF-001 is Accepted", True),
        _c("SEF-OD04", "SFS-W2-01", "OD-SEF-04 is resolved", True),
        _c("SEF-CON", "SFS-W2-01", "CON-N-01..05 and CON-E-01, -02, -04, -05 are implemented"),
        _c("SEF-FULL", "SFS-W2-01", "SEF GATE-SEF-FULL is green"),
        _c("SEF-B6", "SFS-W2-01", "SEF scoped B6 (T-P12-003) is complete"),
        _c("SEF-OD10", "SFS-W2-01", "OD-SFX-10 is signed", True),
        _c("SEF-CONSUMER", "SFS-W2-01", "SEF-X records SFX as intake consumer (C-SEF-01)"),
        _c("SEF-DISPOSITIONS", "SFS-W2-01", "C-SEF-01, -02 and -03 have recorded dispositions"),
    ),
    "GATE-SFX-FULL": (
        _c("FULL-W5-01-04", "SFS-W5-08", "SFS-W5-01..04 verified end to end in AGENTIC_ENGINEERING on certified SEF-X"),
        _c("FULL-REF1-MATCH", "Part IV N2", "REF-1 includes three-way matching"),
        _c("FULL-HO", "1.8.3", "HO-1..HO-7 are green"),
        _c("FULL-NETWORK", "SFS-W5-08", "network restriction is proven (C-SEF-02)"),
        _c("FULL-SCAFFOLD", "SFS-W5-08; 4.3 A1", "no scaffold-only run is counted"),
        _c("FULL-SUITE", "SFS-W5-08", "the full qualification suite incl. R2 adversarial is green at the SHA"),
        _c("FULL-CERTIFIER", "SFS-W5-08; 4.3 A3", "certifier, GEN evaluator and GEN author did not implement", True),
        _c("FULL-REBIND", "SFS-W5-08", "every post-freeze reporting wave is re-bound and recorded (ACT-N11)"),
        _c("FULL-ECAP01", "SFS-W5-08", "C-ECAP-01 is resolved"),
        _c("FULL-A2", "4.3 A2", "business and code verdicts are separate"),
        _c("FULL-A4", "4.3 A4", "parity is 100%"),
        _c("FULL-A5", "4.3 A5", "no measured value without a run artifact at the pinned SHA"),
        _c("FULL-A6", "4.3 A6", "the H11 invariants hold"),
        _c("FULL-TRACE", "SFS-W5-08", "no critical requirement is unmapped"),
        _c("FULL-NO-BYPASS", "SFS-W5-08", "SEF consumption and grant evidence show no handoff bypass"),
        _c("FULL-AUTHORITY", "SFS-W5-08", "no new violation, manifest unchanged, no new authority"),
        _c("FULL-TEXT", "SFS-W5-08", "the certification text is published", True),
        _c("FULL-OD06", "SFS-W5-08", "OD-SFX-06 is signed", True),
        _c("FULL-OD09", "SFS-W5-08", "OD-SFX-09 is signed", True),
        _c("FULL-OD-ECAP16", "SFS-W5-08", "OD-ECAP-16 is signed", True),
    ),
}

#: Task acceptances the runners need. They are not gates: each is one signed condition that the
#: evaluator judges from the same evidence file. None is recorded until its owner records it.
ACCEPTANCES: dict[str, Condition] = {
    condition_id: _c(condition_id, "delivery specification", f"{condition_id} is accepted", True)
    for condition_id in (
        *(f"SFS-W1-{n:02d}" for n in range(1, 7)),
        *(f"SFS-W2-{n:02d}" for n in range(2, 13)),
        *(f"SFS-W3-{n:02d}" for n in range(1, 5)),
        *(f"SFS-W4-{n:02d}" for n in (2, 4, 5)),
        "SEF-GRANT-VALIDATION-ACCEPTANCE",
    )
}
