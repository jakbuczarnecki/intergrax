# © Artur Czarnecki. All rights reserved.
# ruff: noqa: E501
"""Data of the AFS-W2-03-P28 rework: C1 survivor checks, C3 lines, C4 questions, reroutes.

Read by build_eder_second_operator_package_p28.py. Nothing here changes a register row.
"""

from __future__ import annotations

OD = "docs/project/maintainers/qualification/eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md"
ODR = "docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md"
D171 = "docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_SIGNATURE_RECORD_D0171_AFS_W2_03_P18.md"
P26 = "docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_PRE_G2_OPERATOR_DECISIONS_Q1_Q4_AFS_W2_03_P26.md"
P10 = "docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md"
SPEC = "docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md"

# ---- C1: survivor coverage not shown from the two row texts (taken off the card) --------------------------------
# Closure conditions of all these rows are the register template text, so the comparison rests on title, source
# evidence and the P23 note. Each entry says why coverage is not shown and what the row needs.
C1_NOT_CONFIRMED: dict[str, str] = {
    "EDER-D-0332": "survivor D-0344 covers only part of the subject; the retention/SLO part is also in D-0341",
    "EDER-D-0343": "its second survivor D-0371 is a different subject (live qualification); only D-0354 covers the part",
    "EDER-D-0455": "records a different record line than survivor D-0449",
    "EDER-D-0457": "records a different record line than survivor D-0450",
    "EDER-D-0290": "spans P1, R1 and R7-Q; survivor D-0268 alone does not cover it (the table also names D-0269 and D-0270)",
    "EDER-D-0475": "also covers D-0269; survivor D-0270 alone does not",
    "EDER-D-0533": "coverage by the survivor is not shown from the row texts",
    "EDER-D-0534": "coverage by survivor D-0246 is not shown from the row texts",
    "EDER-D-0544": "survivor D-0273 is a different subject (B6 replay log)",
    "EDER-D-0550": "survivor D-0444 is a different subject",
    "EDER-D-0506": "survivor F-0073 closes by a doc patch that would not produce the logs this row needs",
}

# ---- reroutes of C3 and C4 rows (route, scope, group, owner task, why) -------------------------------------------
RE: dict[str, tuple[str, str, str, str, str]] = {
    "EDER-D-0125": (
        "R5",
        "docs/records",
        "R5-REVIEW-DOC",
        "non-author reviewer",
        "FIXED_AT_HEAD: the reviewer confirms the closure condition against the committed run of the named test",
    ),
    # C3 rows that are work, not acceptance
    "EDER-D-0658": (
        "R5",
        "code",
        "R5-FIX-FAILOPEN",
        "PDC-X D2 lane PDC-P5-D6",
        "closure text asks for a product-code fix (RAG fallback is fail-open) and a test: a defect, not a limitation",
    ),
    "EDER-D-0672": (
        "R5",
        "docs/records",
        "R5-REVIEW-DOC",
        "non-author reviewer",
        "closure text asks a non-author reviewer to confirm two roadmap lines; no acceptance is asked",
    ),
    "EDER-D-0751": (
        "R5",
        "docs/records",
        "R5-OWNED-DEFECT",
        "AFS-W2-08-P52",
        "live defect (red gate); owner task AFS-W2-08-P52 per packet P10 F3",
    ),
    "EDER-D-0757": (
        "R5",
        "later run",
        "R5-OWNED-DEFECT",
        "AFS-W2-08-P54",
        "needs the QUAL-X replay at a later SHA (same replay as D-0097); owner task AFS-W2-08-P54 per packet P10 F3",
    ),
    "EDER-F-0043": (
        "R5",
        "docs/records",
        "R5-REVIEW-DOC",
        "non-author reviewer of QINF-01 evidence",
        "the row says the debt was cured later by QINF-01: a reviewer checks that evidence; no acceptance is asked",
    ),
    "EDER-F-0169": (
        "R5",
        "later run",
        "R5-OWNED-DEFECT",
        "AFS-W6-05 and AFS-W6-06 (independent re-execution)",
        "held until the D-0751 test is green and the two re-pinned counters are re-executed independently (packet P10 F2d)",
    ),
    # C4 rows with a recorded decision: agent work or review
    "EDER-D-0157": (
        "R5",
        "docs/records",
        "R5-DIFF-CHECK",
        "agent diff check, then non-author reviewer",
        "OD-DUPX-01 is dormant; the closure is a diff check that lists no production delta in the DUP-X scope",
    ),
    "EDER-F-0026": (
        "R5",
        "docs/records",
        "R5-RECORDED-DECISION",
        "ARCH-FREEZE owner (wording)",
        "DP-42 and DP-12 are recorded",
    ),
    "EDER-F-0052": ("R5", "docs/records", "R5-RECORDED-DECISION", "ARCH-FREEZE owner (wording)", "DP-41 is recorded"),
    "EDER-F-0063": (
        "R5",
        "docs/records",
        "R5-RECORDED-DECISION",
        "non-author reviewer",
        "DP-45 is recorded; the reviewer checks whether it names conditions C5 and C8",
    ),
    "EDER-F-0066": (
        "R5",
        "later run",
        "R5-RECORDED-DECISION",
        "AFS-W2-10 and AFS-W4E-03 (settings by the repository owner)",
        "OD-REM-07 and AF-SPEC-C3 are recorded",
    ),
    "EDER-F-0071": ("R5", "docs/records", "R5-RECORDED-DECISION", "ARCH-FREEZE owner (wording)", "DP-09 is recorded"),
    "EDER-F-0087": (
        "R5",
        "docs/records",
        "R5-RECORDED-DECISION",
        "ARCH-FREEZE owner (WP-4 classification)",
        "DP-64 and AF-SPEC-C3 are recorded; D-0171 covers the development branch part",
    ),
    "EDER-F-0117": (
        "R5",
        "docs/records",
        "R5-RECORDED-DECISION",
        "ARCH-FREEZE owner",
        "DP-56 and DP-57 are published; the spec's 20 concerns now exist for the comparison",
    ),
    "EDER-F-0152": (
        "R5",
        "docs/records",
        "R5-OWNER-PACKAGE",
        "ECS-S3-06 delivered package (plan block LKW-PROOF-SOURCE-PROVENANCE-INTEGRITY)",
        "packet P10 G05-S3-06-PENDING-DELIVERED: an open owner exists",
    ),
    "EDER-F-0162": (
        "R5",
        "docs/records",
        "R5-OWNER-PACKAGE",
        "G3-ARCH-FREEZE-OWNER package",
        "packet P10 G05-S3-06-PENDING-G3: the documented delegate decides, not the Operator",
    ),
    "EDER-F-0165": ("R5", "later run", "R5-RECORDED-DECISION", "FCS re-measure (DP-62)", "DP-62 is recorded"),
    "EDER-F-0175": (
        "R5",
        "code",
        "R5-RECORDED-DECISION",
        "ARCH-FREEZE owner (DP-58, DP-66)",
        "DP-58 and DP-66 are recorded",
    ),
    "EDER-F-0193": (
        "R5",
        "docs/records",
        "R5-OWNER-PACKAGE",
        "ECS-S3-06 G2-OPERATOR-D2-LIMITATION-OWNER package",
        "per-row re-verdict of 43 PDC rows: A or C where an open owner exists; B only with owner and reopen condition",
    ),
    "EDER-F-0194": (
        "R5",
        "docs/records",
        "R5-OWNER-PACKAGE",
        "ECS-S3-06 G2-OPERATOR-D2-LIMITATION-OWNER package",
        "name an owner stage per chain; B only with owner and reopen condition",
    ),
    "EDER-F-0197": (
        "R5",
        "docs/records",
        "R5-OWNER-PACKAGE",
        "ECS-S3-06 G2-OPERATOR-D2-LIMITATION-OWNER package",
        "reassign each HIST item to a live owner; B only where none exists",
    ),
    "EDER-F-0215": ("R5", "docs/records", "R5-RECORDED-DECISION", "ARCH-FREEZE owner (DP-49)", "DP-49 is recorded"),
    "EDER-F-0219": (
        "R5",
        "code",
        "R5-RECORDED-DECISION",
        "ARCH-FREEZE owner (OD-REM-02)",
        "OD-REM-02 is recorded; the finishing step is a parity test",
    ),
}

# ---- C3: one line per row ----------------------------------------------------------------------------------------
C3: dict[str, dict[str, str]] = {
    "EDER-D-0062": {
        "risk": "FRZ-PRD-01 (live production qualification) cannot be PASS at ARCH-FREEZE",
        "evidence": "the row's own closure text declares scope, impact and the reopen trigger; DP-41 (decision session 4, accepted by the Operator) keeps the PROD-Q live slice explicitly OPEN",
        "review": "reopen when the PROD-Q live slice is started",
        "later_task": "PROD-Q live slice (post-freeze, not scheduled in an AFS item); the acceptance only covers the interval until then",
        "rec": "accept: the row declares the limitation",
    },
    "EDER-D-0063": {
        "risk": "FRZ-PRD-02 (live provider qualification) cannot be PASS at ARCH-FREEZE",
        "evidence": "the row's closure text declares scope, impact and trigger; DP-41 keeps the PROD-Q live slice OPEN",
        "review": "reopen when a live provider profile is configured",
        "later_task": "PROD-Q live slice (post-freeze, not scheduled in an AFS item)",
        "rec": "accept: the row declares the limitation",
    },
    "EDER-D-0064": {
        "risk": "FRZ-REG-08 (live Population B slice) cannot be PASS architecture-scoped; it is not on the checklist L66 Path B list",
        "evidence": "the row's closure text declares scope, impact and trigger; DP-34 (L66 is the only Path B authority) and DP-41",
        "review": "reopen when the PROD-Q live slice starts",
        "later_task": "PROD-Q live slice (post-freeze, not scheduled in an AFS item)",
        "rec": "accept: the row declares the limitation",
    },
    "EDER-D-0535": {
        "risk": "40 of the 48 TRACE-X descendants were never individually reviewed; a defect in them would stay unseen",
        "evidence": "row title states 8 sampled of 48; closure text allows acceptance naming the 40 or reviewing them",
        "review": "reopen when any of the 40 is reviewed or TRACE-X is re-certified",
        "later_task": "none found in the row, the table note or the specification; reviewing the 40 would be new work",
        "rec": "accept scoped to the 40 unreviewed descendants: the row title states the sample",
    },
    "EDER-D-0562": {
        "risk": "the EBH-6 certification holds only at f27bfaf2 and says nothing about later product state",
        "evidence": "row title states the point-in-time binding; closure text asks the acceptance to say so",
        "review": "reopen when a product path of EBH-6 changes after f27bfaf2 or EBH-6 is re-certified",
        "later_task": "none found in the row, the table note or the specification",
        "rec": "accept: the row declares the limitation",
    },
    "EDER-F-0015": {
        "risk": "97 stage IDs exist only as section 5 ledger rows with no section 3 table row; a stage could be missing from the stage table unseen",
        "evidence": "the row states a fact found by the audit; no source declares it a limitation; the closure text asks for owner, scope, impact class and expiry",
        "review": "none declared; would have to be set by the Operator",
        "later_task": "none found; the alternative is a docs task adding the 97 table rows (agent work)",
        "rec": "no recommendation to accept: the row's text does not declare the limitation; the options are to accept with owner and expiry or to order the table rows",
    },
}

# ---- C4: per-row question, options, recommendation, consequence, citation ---------------------------------------
# card = True: the row stays on the Operator card (a question only the Operator can answer).
# card = False and not in RE: stays R6 but is not asked now (dependent), with the reason.
C4: dict[str, dict[str, object]] = {}


def _q(ids: str, **kw: object) -> None:
    for i in ids.split():
        C4["EDER-" + i] = dict(kw)


_q(
    "D-0016",
    qid="Q1",
    card=True,
    question="Your acceptance of OPEN-BP-01 for D-0171 (development only, main stays strict) states 'Same condition as D-0016 and D-0021' in the register. Does that acceptance also settle D-0016?",
    options="A: yes, D-0016 is accepted on the same terms (scope development branch only, impact stays, reopen trigger 'required checks enabled on development or compensating control degrades'). B: no, D-0016 stays open and needs live branch protection.",
    recommendation="A. D-0171 and D-0016 carry the same condition text (OD-ENT-02), and D-0171's own closure text says so; AF-SPEC-C3 sets no required check on development, so option B cannot be met by the specification as written.",
    consequence="A: D-0016 is named in the Operator-tier register PR next to D-0171 (EXCEPTION_ACCEPTED, impact unchanged); B: the row stays TRIAGED and is blocked by the settings of AFS-W2-10.",
    cite=f"{D171} (D-0171 decision of 2026-12-14); {ODR}:30 (OD-ENT-02); {SPEC} AFS-W2-10 (AF-SPEC-C3)",
)
_q(
    "D-0065 F-0196 F-0204",
    qid="Q2",
    card=True,
    question="Delegated sessions wrote plain 'operator @' lines (D-0065: five EVOL-X lines; F-0196: seven HIST answers; F-0204: delegation record is gitignored). How are they treated?",
    options="A: you re-sign each named line in a tracked record. B: you declare them 'process_enforced only' (no independence claim), as you decided for F-0067 in P26 Q3. C: for F-0204 only, the delegation record is published under a tracked path (agent work if the file can be retrieved).",
    recommendation="B for D-0065 and F-0196, C for F-0204 when the file exists, else B. Reason: you already ruled B for the same pattern in P26 Q3; A needs you to re-read twelve lines and gives no new evidence.",
    consequence="B: each row gets an explicit limitation record via an Operator-tier PR (EXCEPTION_ACCEPTED, scoped, naming every line) and leaves the open count; A: rows close after your signature; C: agent publishes the record and links the dependent rows.",
    cite=f"{P26} (Q3, F-0067); {P10} (F2 group, D-0775 note: no tracked Operator ratification exists)",
)
_q(
    "D-0083",
    qid="Q3",
    card=True,
    question="Is the hung process tree from the aborted worker run (bash 65368 -> uv -> pytest) still on your machine?",
    options="A: it is gone (host restarted or terminated): you say so in one line. B: it is still there: you terminate it (the auto-mode classifier denied the agent). C: not worth tracking: record N/A.",
    recommendation="A or B by the fact, then a one-line note. Reason: only you can see the host; an N/A needs your word as well, so asking costs the same line.",
    consequence="A/B: the agent writes the tracked, dated note with your statement and a reviewer closes the row; C: the row is withdrawn by you (Operator-set state).",
    cite="the row's closure_condition (Operator confirms in a tracked dated note); EDER_TRIAGE_OPERATOR_LIST.md (record N/A, not an acceptance)",
)
_q(
    "D-0163",
    qid="Q4",
    card=True,
    question="Outcome of the architectural reconciliation W1-PROD-ADR for the invoker tenant guard retained at 5df074fcb (interim fail-closed): approve retroactively, rework, or revert?",
    options="A: approve retroactively (guard stays; the existing ADR records scope and impact). B: rework (new code and tests, planned). C: revert (guard removed, a security-relevant regression risk).",
    recommendation="A. Read at 008513a0e: intergrax/runtime/nexus/tools/invoker.py:664 _require_current_attempt_authorization refuses a tool invocation whose invocation_context.tenant_id (:681-682) differs from the run's state.tenant_id (:683), when both are non-blank (:685); it traces tool_invocation_denied (:688-700) and raises ToolScopeViolationError (:702). It is called before each physical execution (:549, :1464, :2224). It fails closed on a mismatch; a missing or blank projected tenant is not refused by this guard (it passes to the scope policy), so it is a mismatch guard, not a presence guard. tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_cross_tenant.py:48 (1 test, passes at the tip) proves the refusal. An ADR already covers it: docs/project/maintainers/architecture/ADR/ADR-EBH-7-W1-PROD-DELTA-RUNTIME-TOOL-INVOKER-TENANT-GUARD.md, Status Accepted (OD-EBH7-01, retain), which rejects a revert and a second tenant resolver, and whose reconciliation addendum (Wave A3, audit HEAD 8b7661af1) finds the guard necessary defense in depth with no parallel owner and any further product change optional. So A needs no code: you record that this ADR is the W1-PROD-ADR outcome; B and C are not supported by the ADR.",
    consequence="A: no ADR needs drafting (it exists); you record that it is the W1-PROD-ADR outcome and a reviewer confirms the closure condition, then D-0166 can be asked; B: row goes R5 code; C: row goes R5 code with a regression test.",
    cite=f"{P10} (D-0163: retain as accepted residual only with the W1-PROD-ADR result); docs/project/maintainers/architecture/ADR/ADR-EBH-7-W1-PROD-DELTA-RUNTIME-TOOL-INVOKER-TENANT-GUARD.md (Accepted, retain)",
)
_q(
    "D-0660",
    qid="Q5",
    card=True,
    question="Is graceful worker shutdown with host drain (PDC-D7-R014, lane PDC-P6) commissioned?",
    options="A: commissioned (the test is the proof). B: declined, with an exception record (scope, impact, reopen trigger).",
    recommendation="A. Reason: the lane's tests pass at head (xd05 drain 2 passed, rw_recovery 3 passed, EDER_P28_GATE_RUNS.txt) so the capability exists; B would accept a risk that no longer exists.",
    consequence="A: a tracked decision commissions the lane; a non-implementer reviewer then closes the row on the committed test log; B: EXCEPTION_ACCEPTED via the Operator-tier PR.",
    cite=f"{P10} (D-0660 closure candidate); EDER_P28_GATE_RUNS.txt (re-run at head)",
)
_q(
    "D-0104 D-0109",
    qid="Q6",
    card=True,
    question="MCP v1 has no multi-definition ASGI compose (D-0104, REQ-MCP-S-03) and no concurrent session cap (D-0109, REQ-MCP-O-02). Build them or accept as v1 limitations?",
    options="A: accept as v1 limitations: the claims were corrected in P11; reopen when the feature is built or the claim text changes. B: commission MCP-P2-04 and MCP-P3-06 (code and tests).",
    recommendation="A. Reason: the P23 table (group G-MCPGAP) records both as declared gaps with corrected claims; building them is new product scope not required by a freeze criterion.",
    consequence="A: both rows EXCEPTION_ACCEPTED through the Operator-tier PR; B: both rows go R5 code with owner tasks.",
    cite="EDER_SETTLEMENT_REPORT_AFS_W2_03_P23.md (group G-MCPGAP); closure_condition of both rows",
)
_q(
    "F-0005",
    qid="Q8",
    card=True,
    question="Is import-linter adopted, or are the AST gates (tests and scripts/maintenance/check_*.py) the canonical tier-boundary mechanism?",
    options="A: AST gates are canonical (named by ID in the register, claim tied to WP-1 seam results). B: adopt import-linter (a new tool in the repository).",
    recommendation="A. Reason: the gates exist and are enforced today; B adds a tool dependency, which is a reserved decision, for no new coverage. The operator list cites OD-REM-04, but that decision is about a consolidated register and does not answer this question.",
    consequence="A: agent names the gates in the register and ties the claim, a reviewer closes the row; B: row goes R5 code and a new-tool qualification.",
    cite=f"{ODR}:73 (OD-REM-04: does not decide this); closure_condition of the row",
)
_q(
    "D-0166",
    qid="deferred",
    card=False,
    question="Approve or reject the scoped CLOSED status naming each remaining normative RPL gap.",
    options="A: approve naming each residual. B: reject.",
    recommendation="not asked now: it depends on D-0163, D-0164 and D-0165; ask after Q4 is answered",
    consequence="until then the row stays TRIAGED; an agent can draft the residual list now",
    cite=f"{P10} (D-0166: scoped closure naming each residual; depends on D-0163, D-0164, D-0165)",
)
# rows with a recorded decision or an owner package: not a question (route R5)
_REC = {
    "D-0125": "pre-G2 product check (EDER_SECOND_OPERATOR_PACKAGE_AFS_W2_03_P28.md, Product work before G2): FIXED_AT_HEAD, the key business_agents_deploy_enabled is in intergrax/applications/contracts/business_agent_deployment.py:18,27 (PR 1788), not in HostDeploymentProfile; the reviewer confirms the closure condition against the committed run of the named test (EDER_P28_GATE_RUNS.txt)",
    "D-0157": f"{SPEC} / DUP-X: OD-DUPX-01 is dormant; the diff check and the NOT_TRIGGERED marking are the finishing step; the Operator phrase is asked only if a production delta exists",
    "F-0026": f"{OD} (DS-1 DP-12, DS-4 DP-42): DIST-SCALE-X stays BLOCKS until independent evidence exists; the work is one SCENARIO-GATE wording",
    "F-0052": f"{OD} (DS-4 DP-41): PROD-Q live slice is explicitly OPEN; the work is one wording",
    "F-0063": f"{OD} (DS-4 DP-45): MCP-SERVER-X scoped limitations; reviewer checks whether C5 and C8 are named, else the question returns",
    "F-0066": f"{ODR}:76 (OD-REM-07: live enforcement by a separate controlled plan); {SPEC} AFS-W2-10 (settings S01-S03 by the repository owner); its closure condition names the historical enforcement-trial ruleset that AF-SPEC-C3 says is not performed (a closure-condition rewrite is an Operator-tier edit)",
    "F-0071": f"{OD} (DS-1 DP-09): one status and the artefact or audit preserved",
    "F-0087": f"{OD} (DS-5 DP-64) and AF-SPEC-C3; the development-branch part is covered by the D-0171 acceptance ({D171}); EVOL-06 and EVOL-07 parts are WP-4 classification",
    "F-0117": f"{OD} (DS-5 DP-56, DP-57): published; the specification's concerns now exist for the comparison; then close on the evidence",
    "F-0152": "packet P10 G05-S3-06-PENDING-DELIVERED: the delivered ECS-S3-06 package has an open owner; the plan block LKW-PROOF-SOURCE-PROVENANCE-INTEGRITY is checked in the roadmap",
    "F-0162": "packet P10 G05-S3-06-PENDING-G3: decided by the documented delegate of the G3-ARCH-FREEZE-OWNER package",
    "F-0165": f"{OD} (DP-62 recommended option accepted): re-measure the envelopes at FCS or label them pre-D7 with the approved wording",
    "F-0175": f"{OD} (DP-58, DP-66): semantic wrappers in nightly and weekly automation; six unmapped FRZ families declared stage-gate-only",
    "F-0193": "packet P10 G05-S3-06-PENDING-G2: per-row re-verdict of the 43 PDC gap rows (A or C where an open owner exists); an Operator question arises only for a row that gets B",
    "F-0194": "ECS-S3-06 package G2-OPERATOR-D2-LIMITATION-OWNER: name an owner stage per chain and re-rate F-D7-20; B only with owner and reopen condition",
    "F-0197": "ECS-S3-06 package G2-OPERATOR-D2-LIMITATION-OWNER: reassign each HIST item to a live owner",
    "F-0215": f"{OD} (DP-49 recommended option accepted): each chain ends at a stage that owns the concern; closed-stage terminals get a successor",
    "F-0219": f"{OD} / {ODR} (OD-REM-02): per-model canonical owner and a parity or projection test",
}
for _i, _c in _REC.items():
    C4["EDER-" + _i] = {
        "qid": "recorded",
        "card": False,
        "question": "none: the answer already exists",
        "options": "n/a",
        "recommendation": "execute the recorded decision as agent work or review",
        "consequence": "no Operator step unless the check described under cite shows the decision does not cover the row",
        "cite": _c,
    }
