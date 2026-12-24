# AFS-W7: selective requalification scope at the M3 candidate 9d91c8120c (impact map, no verdict)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (section 1.8a rule 2; stage W7; Appendix A). Item: AFS-W7-05-P63.

This record is an impact map. It states no verdict, no PASS, no promotion and no carry-over confirmation, and it changes no status, requirement or exception. A class in this record says what has to happen to a row, not how the row stands.

## Identities

| name | SHA | note |
| --- | --- | --- |
| OLD (previous M3) | `026479a835588a281517cf302e390e6770b725bc` | the evidence being assessed |
| NEW (M3 candidate of AFS-W6-11) | `9d91c8120c83b6de36e1d7f164f78e351ee97002` | the pin record is a separate item (AFS-W7-01-R2); this record does not pin or ratify it |
| G2 | `ac333eac83a428f0db1f986fe63234cfb826320f` | held paths of NEW are fixed against it |
| FCS | `913a48767b831106ba84594455a070e24cbcb7ce` | |

Tables are in [`AFS_W7_M3_9D91C812_REQUALIFICATION_SCOPE_evidence/`](AFS_W7_M3_9D91C812_REQUALIFICATION_SCOPE_evidence/).

## Result

| class | rows |
| --- | --- |
| CARRY-OVER-CANDIDATE | 0 |
| RE-AUDIT | 214 |
| UNCERTAIN (treated as re-audit) | 8 |
| OPERATOR | 3 |

A published independent verdict bound to OLD exists for 78 rows (61 PASS, 17 not PASS), one bound to an older SHA for 31 rows, and none for 116 rows. The other first-audit verdicts at OLD are local session records and are not citable here.

No row meets the definition of a carry-over candidate. For 23 of the 61 published PASS rows every path named by the row and by its verdict evidence is byte-identical at OLD and NEW (`git diff --quiet`, exit 0): FRZ-PLG-05, FRZ-REL-08, FRZ-REL-09, FRZ-REL-10, FRZ-CTL-06, FRZ-CTL-07, FRZ-CTL-09, FRZ-CTL-11, FRZ-CTL-12, FRZ-PRD-06, FRZ-PRD-12, FRZ-EVOL-01, FRZ-EVOL-02, FRZ-EVOL-03, FRZ-EVOL-05, FRZ-EVOL-07, FRZ-EVOL-08, FRZ-EVOL-09, FRZ-EVOL-10, FRZ-HRN-08, FRZ-DOC-04, FRZ-FRZ-03, FRZ-TEN-10. They are still RE-AUDIT because changed files are mapped to them, mostly through family-level mapping (Part C). A party that did not produce the evidence may narrow that mapping file by file; this record does not do so. The same applies to the global test environment change (`tests/conftest.py` gained autouse integration-catalog fixtures; `pyproject.toml` registers the `cuda` marker), which touches every test run.

Any carry-over, for any row, still needs the confirmation of a party that did not produce the evidence (section 1.8a rule 2). This record does not give it.

## Part A: changed files

`git diff --name-status -M OLD NEW`: 615 entries (A 191, D 1, M 421, R 2; 617 paths without rename detection). Held paths: 147, decided by `is_held` of `scripts/governance/held_paths.py` (the list the held-path freeze record `held_path_freeze.v1.json` is enforced with). Table: `changed_files.tsv`.

| area | files | held |
| --- | --- | --- |
| tests/unit | 170 | 0 |
| program-record | 135 | 0 |
| docs/project | 79 | 0 |
| intergrax/runtime | 40 | 40 |
| applications | 34 | 34 |
| tests/qualification | 25 | 0 |
| platform_proofs | 22 | 0 |
| intergrax/applications | 12 | 12 |
| tests/integration | 12 | 0 |
| intergrax/queueing | 10 | 10 |
| intergrax/tools | 10 | 10 |
| testing_support | 9 | 0 |
| intergrax/fastapi_core | 8 | 8 |
| intergrax/integrations | 7 | 7 |
| tests/system | 7 | 0 |
| intergrax/agents | 4 | 4 |
| scripts/governance | 4 | 4 |
| intergrax/scaffold | 3 | 3 |
| tests/acceptance | 3 | 0 |
| intergrax/contracts | 2 | 2 |
| intergrax/debug | 2 | 2 |
| intergrax/platform | 2 | 2 |
| intergrax/rag | 2 | 2 |
| root | 2 | 1 |
| tests/e2e | 2 | 0 |
| tests/fixtures | 2 | 0 |
| agents | 1 | 1 |
| intergrax/collaborative_work | 1 | 1 |
| intergrax/distributed | 1 | 1 |
| intergrax/websearch | 1 | 1 |
| scripts/maintenance | 1 | 1 |
| scripts/observer | 1 | 1 |
| tests/conftest.py | 1 | 0 |

## Part B: evidence inventory

`evidence_items.tsv`, 322 items. An item bound to a SHA older than OLD says so in `bound_sha`. For each local run the table names the runs at NEW that execute its files, or the files and the command shape for a local run at NEW. Of 138 local run scopes published for OLD (134 of them in the run index table), 130 have at least one file that no run at NEW read here executes in full (923 distinct files). No run was started by this package.

| kind | items |
| --- | --- |
| CI run | 77 |
| JUnit file | 7 |
| activation record | 1 |
| audit run | 1 |
| audit verdict | 3 |
| clean checkout | 1 |
| closure record | 1 |
| confirmation | 1 |
| counters | 3 |
| digest pins | 1 |
| environment manifest | 1 |
| evidence file | 38 |
| inventory | 2 |
| local run | 138 |
| probe | 1 |
| qualification | 1 |
| record | 42 |
| register | 1 |
| ruleset snapshot | 1 |
| ruling | 1 |

A file under `tests/unit` counts as executed by `ci full` only when all its tests carry the `gate` marker and the file has no `no_ci` mark; the `governance` directory counts through the full dispatch; the qualification sets count only through pt_b01 and pt_v03. A run at NEW that names the same files still has to be compared node by node before it replaces a local run.

### Runs at NEW, each read with `gh run view`

| run | name | head SHA | conclusion |
| --- | --- | --- | --- |
| 51549282721 | Regression gate, push | NEW | success (governance-fast job 159317050470 success) |
| 51549282779 | boundary-gates, push | NEW | success |
| 51553389970 | ci full, dispatch | NEW | success, attempt 2 |
| 51549521490 | ci full, dispatch | NEW | failure, attempt 1: shard `runtime`, `test_l3r8_cross_process_terminal_wins_before_revocation` failed with `OperationalError: disk I/O error` from SQLite; the cause is not established |
| 51549501975 | ENT-AUDIT-X nightly, dispatch (artifact FULL) | NEW | success |
| 51549507150 | ENT-AUDIT-X nightly, dispatch (artifact FREEZE) | NEW | success |
| 51549532238 | ci pt_b01 | NEW | success |
| 51553403412 | ci pt_b02 | NEW | success |
| 51553964131 | ci pt_v03 | `280bb9eb19af1df634258d7ad1ae82231a984025` | success; the workflow checks out `qualification_sha` (NEW, per the run title) and fails unless HEAD equals it |
| 51553970662 | ci ebh7_p3_l3 | `280bb9eb19af1df634258d7ad1ae82231a984025` | success; `TEST_EXECUTION_SHA` = NEW in the run log, replay HEAD 280bb9eb, which differs from NEW under `docs/` only |

## Part C: impact of each changed file

Each file takes the first source that maps it: (0) global test environment, listed apart; (1) a path named by a row's matrix cells; (2) a path named by that row's previous published verdict evidence; (3) the matter headings of OD-AF-50 Part 0 and Part 1; (4) the family of the path (rules in `family_path_rules.tsv`; `4-program-record` are records of the program itself). `UNMAPPED` files count against every row of every family.

| mapping source | files | of which held |
| --- | --- | --- |
| 0-global-test-environment | 2 | 1 |
| 2-verdict-evidence | 12 | 2 |
| 3-od-af-50 | 100 | 99 |
| 4-family | 366 | 45 |
| 4-program-record | 135 | 0 |

Paths named only in a checklist cell are not one of these sources; they add rows to 3 files (column `added_by_checklist_cell`). 423 changed files are named by at least one gate, manifest, digest or test file (column `files_that_name_this_path`). Column `tests_that_import_or_are_it` lists the test files that import the module directly.

The matrix cells of most rows name no concrete path (`tier+ENT manifest`, `ENT-A / stage pytest`), and OD-AF-50 names no FRZ row except FRZ-BND-03. The row assignment of the OD-AF-50 headings is a reading of their matter made by this package.

## Part D: rows

`rows.tsv` has one line for each of the 225 rows: matrix status (a snapshot older than OLD), W7 owner, previous published verdict with auditor label and bound SHA, inputs, changed inputs, mapped files, changed modules in the import closure of the evidence tests, class and reason. For rows with a non-PASS verdict it lists the commits of the delta that touch their mapped or named files; a listed commit is not a claim that it repairs the row.

| family | rows | carry-over candidate | re-audit | uncertain | operator | published verdict at OLD | W7 owner |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AUD | 10 | 0 | 10 | 0 | 0 | 3 | W7-05 |
| BND | 6 | 0 | 6 | 0 | 0 | 0 | W7-08 |
| CFG | 8 | 0 | 8 | 0 | 0 | 4 | W7-05 |
| CMP | 8 | 0 | 8 | 0 | 0 | 0 | W7-07 |
| CTL | 12 | 0 | 12 | 0 | 0 | 5 | W7-05 |
| CTR | 6 | 0 | 6 | 0 | 0 | 0 | W7-09 |
| DEBT | 6 | 0 | 3 | 3 | 0 | 3 | W7-10 |
| DOC | 6 | 0 | 6 | 0 | 0 | 1 | W7-11 |
| EVOL | 10 | 0 | 10 | 0 | 0 | 9 | W7-05 |
| EXE | 7 | 0 | 7 | 0 | 0 | 3 | W7-05 |
| FRZ | 13 | 0 | 13 | 0 | 0 | 8 | W7-05 |
| GOV | 10 | 0 | 10 | 0 | 0 | 5 | W7-05 |
| HRN | 8 | 0 | 8 | 0 | 0 | 8 | W7-05 |
| OBS | 7 | 0 | 7 | 0 | 0 | 0 | W7-12 |
| OWN | 5 | 0 | 5 | 0 | 0 | 1 | W7-13 |
| PLG | 8 | 0 | 7 | 0 | 1 | 1 | W7-14 |
| PRD | 12 | 0 | 10 | 0 | 2 | 4 | W7-15 |
| REC | 10 | 0 | 10 | 0 | 0 | 1 | W7-05 |
| REG | 10 | 0 | 10 | 0 | 0 | 2 | W7-16 |
| REL | 11 | 0 | 11 | 0 | 0 | 8 | W7-17 |
| RPL | 4 | 0 | 4 | 0 | 0 | 0 | W7-18 |
| SEC | 10 | 0 | 10 | 0 | 0 | 8 | W7-19 |
| STA | 8 | 0 | 8 | 0 | 0 | 1 | W7-05 |
| TEN | 12 | 0 | 12 | 0 | 0 | 3 | W7-06 |
| TRC | 12 | 0 | 12 | 0 | 0 | 0 | W7-05 |
| TYP | 6 | 0 | 1 | 5 | 0 | 0 | W7-20 |
| total | 225 | 0 | 214 | 8 | 3 | 78 |  |

Rows with a published PASS at OLD and why each is classed as it is (commands and exit codes in `carry_over_commands.txt`):

| row | class | reason |
| --- | --- | --- |
| FRZ-AUD-08 | RE-AUDIT | 43 changed file(s) mapped |
| FRZ-AUD-09 | RE-AUDIT | 43 changed file(s) mapped |
| FRZ-AUD-10 | RE-AUDIT | 43 changed file(s) mapped; row text changed: checklist |
| FRZ-CFG-02 | RE-AUDIT | 1 named/evidence path(s) changed; 33 changed file(s) mapped |
| FRZ-CFG-04 | RE-AUDIT | 1 named/evidence path(s) changed; 33 changed file(s) mapped |
| FRZ-CFG-06 | RE-AUDIT | 1 named/evidence path(s) changed; 33 changed file(s) mapped |
| FRZ-CFG-08 | RE-AUDIT | 1 named/evidence path(s) changed; 33 changed file(s) mapped |
| FRZ-CTL-06 | RE-AUDIT | 2 changed file(s) mapped; row text changed: checklist |
| FRZ-CTL-07 | RE-AUDIT | 2 changed file(s) mapped; row text changed: checklist |
| FRZ-CTL-09 | RE-AUDIT | 2 changed file(s) mapped; row text changed: checklist |
| FRZ-CTL-11 | RE-AUDIT | 2 changed file(s) mapped; row text changed: checklist |
| FRZ-CTL-12 | RE-AUDIT | 2 changed file(s) mapped; row text changed: checklist |
| FRZ-DOC-04 | RE-AUDIT | 225 changed file(s) mapped |
| FRZ-EVOL-01 | RE-AUDIT | 4 changed file(s) mapped |
| FRZ-EVOL-02 | RE-AUDIT | 4 changed file(s) mapped |
| FRZ-EVOL-03 | RE-AUDIT | 4 changed file(s) mapped |
| FRZ-EVOL-04 | RE-AUDIT | 1 named/evidence path(s) changed; 5 changed file(s) mapped |
| FRZ-EVOL-05 | RE-AUDIT | 4 changed file(s) mapped |
| FRZ-EVOL-07 | RE-AUDIT | 4 changed file(s) mapped |
| FRZ-EVOL-08 | RE-AUDIT | 4 changed file(s) mapped |
| FRZ-EVOL-09 | RE-AUDIT | 4 changed file(s) mapped |
| FRZ-EVOL-10 | RE-AUDIT | 4 changed file(s) mapped |
| FRZ-EXE-01 | RE-AUDIT | 1 named/evidence path(s) changed; 71 changed file(s) mapped |
| FRZ-EXE-02 | RE-AUDIT | 1 named/evidence path(s) changed; 71 changed file(s) mapped |
| FRZ-EXE-06 | RE-AUDIT | 1 named/evidence path(s) changed; 71 changed file(s) mapped |
| FRZ-FRZ-03 | RE-AUDIT | 257 changed file(s) mapped |
| FRZ-FRZ-04 | RE-AUDIT | 257 changed file(s) mapped |
| FRZ-FRZ-05 | RE-AUDIT | 257 changed file(s) mapped |
| FRZ-FRZ-06 | RE-AUDIT | 257 changed file(s) mapped |
| FRZ-FRZ-07 | RE-AUDIT | 257 changed file(s) mapped |
| FRZ-FRZ-08 | RE-AUDIT | 2 named/evidence path(s) changed; 259 changed file(s) mapped |
| FRZ-FRZ-11 | RE-AUDIT | 257 changed file(s) mapped |
| FRZ-FRZ-12 | RE-AUDIT | 257 changed file(s) mapped |
| FRZ-GOV-02 | RE-AUDIT | 1 named/evidence path(s) changed; 71 changed file(s) mapped |
| FRZ-GOV-04 | RE-AUDIT | 1 named/evidence path(s) changed; 71 changed file(s) mapped |
| FRZ-GOV-05 | RE-AUDIT | 1 named/evidence path(s) changed; 71 changed file(s) mapped |
| FRZ-GOV-06 | RE-AUDIT | 1 named/evidence path(s) changed; 71 changed file(s) mapped; row text changed: checklist |
| FRZ-GOV-07 | RE-AUDIT | 1 named/evidence path(s) changed; 71 changed file(s) mapped |
| FRZ-HRN-03 | RE-AUDIT | 11 changed file(s) mapped; row text changed: checklist |
| FRZ-HRN-04 | RE-AUDIT | 11 changed file(s) mapped; row text changed: checklist |
| FRZ-HRN-05 | RE-AUDIT | 11 changed file(s) mapped; row text changed: checklist |
| FRZ-HRN-06 | RE-AUDIT | 11 changed file(s) mapped; row text changed: checklist |
| FRZ-HRN-07 | RE-AUDIT | 11 changed file(s) mapped; row text changed: checklist |
| FRZ-HRN-08 | RE-AUDIT | 11 changed file(s) mapped; row text changed: checklist |
| FRZ-OWN-01 | RE-AUDIT | 38 changed file(s) mapped |
| FRZ-PLG-05 | RE-AUDIT | 53 changed file(s) mapped |
| FRZ-PRD-06 | RE-AUDIT | 109 changed file(s) mapped; row text changed: checklist |
| FRZ-PRD-12 | RE-AUDIT | 109 changed file(s) mapped |
| FRZ-REC-09 | RE-AUDIT | 1 named/evidence path(s) changed; 11 changed file(s) mapped; row text changed: checklist |
| FRZ-REL-04 | RE-AUDIT | 2 named/evidence path(s) changed; 52 changed file(s) mapped; row text changed: checklist |
| FRZ-REL-06 | RE-AUDIT | 2 named/evidence path(s) changed; 50 changed file(s) mapped; row text changed: checklist |
| FRZ-REL-08 | RE-AUDIT | 48 changed file(s) mapped |
| FRZ-REL-09 | RE-AUDIT | 48 changed file(s) mapped |
| FRZ-REL-10 | RE-AUDIT | 48 changed file(s) mapped |
| FRZ-REL-11 | RE-AUDIT | 2 named/evidence path(s) changed; 50 changed file(s) mapped |
| FRZ-SEC-02 | RE-AUDIT | 3 named/evidence path(s) changed; 124 changed file(s) mapped; row text changed: checklist |
| FRZ-SEC-03 | RE-AUDIT | 3 named/evidence path(s) changed; 124 changed file(s) mapped; row text changed: checklist |
| FRZ-SEC-10 | RE-AUDIT | 121 changed file(s) mapped; row text changed: checklist |
| FRZ-STA-06 | RE-AUDIT | 1 named/evidence path(s) changed; 28 changed file(s) mapped |
| FRZ-TEN-01 | RE-AUDIT | 1 named/evidence path(s) changed; 144 changed file(s) mapped |
| FRZ-TEN-10 | RE-AUDIT | 143 changed file(s) mapped; row text changed: checklist |

Row text of the matrix or the checklist differs between OLD and NEW for 35 rows (column `row_text_changed`).

## Part E: what each W7 task needs at NEW

Independence: every independent audit row is written by a party that did not produce the evidence, including the authors of the repairs in the delta. AFS-W7-03 and AFS-W7-04 are under Q2 (ECAP distinct from AFS-W4-01); AFS-W8-03 must be distinct from AFS-W4-01, AFS-W7-03 and AFS-W7-04. Identity basis of any carry-over: `git diff --quiet OLD NEW -- <every input path>` exit 0, no mapped changed file, no changed dependency, and the confirmation named above. An audit that fails returns its rows to W3.

| task | requires at M3 | previous record (bound SHA) | exists at NEW | to repeat | may carry over | rows in this map |
| --- | --- | --- | --- | --- | --- | --- |
| W7-01 lock | locked SHA = M3, docs residuals closed (V-DEC) | lock record (26e8fa20); lock and run record (OLD) | candidate only; pin item separate | lock record | nothing: bound to a SHA | owns no row in this map |
| W7-02 certifying run | L1-L3, FULL, clean checkout, FRZ-AUD-10 LIVE, EDER populated (V-RUN) | certifying run record (older); B6 verdict and lock/run record (OLD) | B6 audit verdict (not an acceptance), ci full, ENT-AUDIT-X FULL and FREEZE, ebh7 L3 | run record at M3; clean checkout; LIVE ruleset read; EDER counters; known-red evaluation | runs at NEW may be cited; OLD runs may not | owns no row in this map |
| W7-03 ECAP 2.C | FREEZE mode exit 0, BLOCKER, unclassified, expired debt = 0 (V-AUD) | verdict record (4ca3faaa); none at OLD | none | verdict and executable output; auditor distinct from AFS-W4-01 | nothing | owns no row in this map |
| W7-04 VBN | 7 of 7 artefact verdicts (V-AUD) | verdict records (4ca3faaa; OLD) | pt_v03 and pt_b01/b02 runs | 7 verdicts, SQLite annex and PT-Q02 reading against the delta | per artefact only after its inputs are shown identical; not assessed per artefact here | owns no row in this map |
| W7-05 requalification | every scoped row PASS with independent audit row; OD-AF-08 labels; LIM-05 (V-AUD per row) | re-audit, row closing and run index records (OLD) | none row-level | per-row re-acceptance; local runs of Part B; surface classification since OLD | only rows classed CARRY-OVER-CANDIDATE, after confirmation | 108 rows: re-audit 108 |
| W7-06 TEN | 12/12 TEN (N4) | TEN row record (62568be1); re-audit rows TEN-01, TEN-10, TEN-04 (OLD) | pt_b01 | 12 row records; tenant inventory and delta gates | per row as classed | 12 rows: re-audit 12 |
| W7-07 CMP | 8/8 CMP with order-dependence analysis (G-24) | CMP row record (62568be1) | ci full | 8 row records | per row as classed | 8 rows: re-audit 8 |
| W7-08 BND | OPEN = 0, BLOCKED = 0 | BND row record (62568be1) | boundary-gates | 6 row records; layer manifest and import gates | per row as classed | 6 rows: re-audit 6 |
| W7-09 CTR | family promotion | no row record | none row-level | 6 row records | per row as classed | 6 rows: re-audit 6 |
| W7-10 DEBT | family promotion after W7-17 | EDER closure, exception confirmation, OD-AF-47 applications, INV-27 probes (OLD) | none | counters, INV-27 probes (changed code), row records | OD-AF-47 rulings stand as rulings; their evidence does not carry without the identity basis | 6 rows: re-audit 3, uncertain 3 |
| W7-11 DOC | family promotion after W2-02, W5-03..06, W5-08 | re-audit row DOC-04 (OLD) | none row-level | 6 row records; documents changed in the delta | per row as classed | 6 rows: re-audit 6 |
| W7-12 OBS | family promotion | no row record | none row-level | 7 row records | per row as classed | 7 rows: re-audit 7 |
| W7-13 OWN | family promotion | semantic owner list (older); re-audit row OWN-01 (OLD) | ci full | 5 row records; ownership manifest attestation | per row as classed | 5 rows: re-audit 5 |
| W7-14 PLG | family promotion; PLG-02 X-3 | PLG-01 and PLG-04 inventories; re-audit row PLG-05 (OLD) | none | inventories and row records | per row as classed | 8 rows: re-audit 7, operator 1 |
| W7-15 PRD | family promotion; X-1 rows stay OPEN | PRD row record (62568be1); re-audit rows (OLD) | ci full | row records; architecture sub-row A of the A/B rows | per row as classed | 12 rows: re-audit 10, operator 2 |
| W7-16 REG | family promotion | counter review, environment manifest (OLD) | pt_b01, pt_v03 | counters and their review, manifest, clean-checkout delta run | per row as classed | 10 rows: re-audit 10 |
| W7-17 REL | family promotion; residual qualification (N7) | residual qualification record and acceptance review (OLD); re-audit rows (OLD) | ci full | residual review on the changed queueing and external-operation code; row records | per row as classed | 11 rows: re-audit 11 |
| W7-18 RPL | after VBN acceptance | none per row | none | 4 row records after W7-04 | nothing before W7-04 | 4 rows: re-audit 4 |
| W7-19 SEC | family promotion; X-1, X-2 recorded | re-audit rows (OLD); SEC-09 limitation (OD-AF-47) | ci full | row records; the delta changes ingress, tenant and retrieval paths | per row as classed | 10 rows: re-audit 10 |
| W7-20 TYP | family promotion | no row record | none row-level | 6 row records | per row as classed | 6 rows: re-audit 1, uncertain 5 |
| W7-21 coordination | 225 rows / 26 families, counters | none at OLD | none | counter output after W7-05..20; the counter script changed in the delta | nothing | owns no row in this map |
| W7-22 ENTRY | L499 check, ENTRY row (C-DEC) | none | none | after W7-21 | nothing | owns no row in this map |
| W7-23 publications | three ladder rows, executable identity empty | none | none | after W7-02 and W7-03..21 | nothing | owns no row in this map |

W8 inputs that depend on W7: AFS-W8-01 (PFP verification) takes ENTRY from W7-22 and W5-07; AFS-W8-02 and AFS-W8-03 take the baseline and the rows FRZ-FRZ-01, -02, -09, -10, -13, which stay outside W7 promotion. None of them can start on evidence bound to OLD.

### Work packages for parallel execution

Row lists are by the owning W7 task. Order: WP-A first (lock, then certifying run), then WP-B, then WP-C (chain of the specification); WP-D to WP-L may run in parallel after WP-C; WP-M last. Audit preparation (reading the delta, running the listed local files) does not wait, but a verdict does.

| package | tasks | rows | carry-over candidate | re-audit | uncertain | operator | row list |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WP-A lock and certifying run | W7-01, W7-02 | 0 | 0 | 0 | 0 | 0 | no own rows |
| WP-B ECAP 2.C | W7-03 | 0 | 0 | 0 | 0 | 0 | no own rows |
| WP-C VBN and replaceability | W7-04, W7-18 | 4 | 0 | 4 | 0 | 0 | RPL-* |
| WP-D execution and governance | W7-05 | 47 | 0 | 47 | 0 | 0 | EXE-*;GOV-*;REC-*;STA-*;TRC-* |
| WP-E configuration, control, harness | W7-05 | 28 | 0 | 28 | 0 | 0 | CFG-*;CTL-*;HRN-* |
| WP-F evolution and audit | W7-05 | 33 | 0 | 33 | 0 | 0 | AUD-*;EVOL-*;FRZ-* |
| WP-G tenant and security | W7-06, W7-19 | 22 | 0 | 22 | 0 | 0 | SEC-*;TEN-* |
| WP-H composition, boundaries, contracts, types | W7-07, W7-08, W7-09, W7-20 | 26 | 0 | 21 | 5 | 0 | BND-*;CMP-*;CTR-*;TYP-* |
| WP-I debt and reliability | W7-10, W7-17 | 17 | 0 | 14 | 3 | 0 | DEBT-*;REL-* |
| WP-J documentation, ownership, plugins | W7-11, W7-13, W7-14 | 19 | 0 | 18 | 0 | 1 | DOC-*;OWN-*;PLG-* |
| WP-K observability and registries | W7-12, W7-16 | 17 | 0 | 17 | 0 | 0 | OBS-*;REG-* |
| WP-L production readiness | W7-15 | 12 | 0 | 10 | 0 | 2 | PRD-* |
| WP-M counters, entry, publications | W7-21, W7-22, W7-23 | 0 | 0 | 0 | 0 | 0 | no own rows |

Evidence needed first, and who must not be the same:

| package | evidence needed first | must not share an auditor with |
| --- | --- | --- |
| WP-A | M3 pin record; local clean-checkout run; LIVE ruleset read; EDER counters | the producer of those runs |
| WP-B | WP-A run record; ECAP executable output | the AFS-W4-01 auditor; the AFS-W8-03 confirmer |
| WP-C | WP-B verdict; final VBN dossier read against the delta | the dossier author; the AFS-W8-03 confirmer |
| WP-D | local files of the runtime, governance, state and recovery scopes of Part B | authors of the HITL, continuation and run-binding repairs |
| WP-E | config_x, control and harness scopes | authors of the changed harness and control code |
| WP-F | evolution inventories, ENT-AUDIT-X runs, LIVE ruleset | author of the merge-guard change; producer of the audit reissue |
| WP-G | tenant_x inventory, ingress negative tests | authors of the tenant, ingress and sandbox repairs |
| WP-H | boundary gates, composition tests, order-dependence analysis | authors of the changed composition and contract code |
| WP-I | counters, INV-27 probes, residual review | authors of the queueing repairs and of the debt dispositions |
| WP-J | inventories of plugins and providers, manifests | authors of the inventories |
| WP-K | counter recomputation and its review | authors of re-pinned counters |
| WP-L | readiness negative tests, A/B split reading | authors of the host and startup changes |
| WP-M | all row records | it audits nothing; its counters are computed by script |

## Part F: matters reserved to the Operator met on the way

- OD-AF-12: RB-2 activation is reserved.
- OD-AF-18: the live parts of FRZ-PRD-01, -02 and others (X-1) and the NOT_CLAIMED part of FRZ-SEC-05 and -06 (X-2) rest on it.
- OD-AF-46 / OD-AF-52: the wording of FRZ-PLG-02 is open (X-3).
- OD-AF-52: ENTRY (AFS-W7-22) is not decided.
- OD-AF-52: FRZ-FRZ rows, row promotion and CLOSED are not decided.
- OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b: not decided.
- DP-54 and the OD-ENT-01 baseline promotion: not decided.
- Further RESIDUAL acceptances beyond the nine of OD-AF-52 need a new decision.
- Row promotion: the matrix gives `Operator promotion` as the operator gate of rows; no row is promoted here.
- DS-ADM and the AFS-W8-05 decisions (specification section 1.8a) are reserved.
- M3 pin of NEW: handled by the separate item AFS-W7-01-R2 under the specification section 1.8a rule 3; not decided here.
- Auditor independence for B6 at NEW: the verdict record at NEW quotes an Operator chat ruling and states that the formal decision file is pending.

## Method and limits

Method: `build_scope.py.txt` (standard library, CPython 3.13.1, git 2.46.0, gh 2.94.0 `run view` for run names and head SHAs), run from the repository root; the working tree equals NEW for all code (later commits on the branch base change documents only). Paths are resolved from matrix cells, verdict texts and run scope files by exact path, unique basename, test function name and run name. A verdict file that states evidence only for the whole file (letter a) applies it to each of its rows. Import closure is static (`ast`), over first-party modules.

Assumptions: the published verdict files and the row list of the re-audit record are complete for published verdicts at OLD; the section 9 correction of that record (SEC-01, TEN-04 not PASS) is applied; FRZ-PRD-01 and -02 are treated as OPERATOR for their whole-row X-1, FRZ-PLG-02 for X-3; rows of the W8 set and rows with a sub-row under X-1 are classed by mapping like any other and marked in `notes`.

Not checked: no test was run and no CI was started; node counts of runs at NEW were not compared with runs at OLD; JUnit artifacts of runs at NEW were not downloaded; run logs other than those named above were not read; dynamic imports, data files read at run time and subprocess use are outside the import closure; the VBN artefacts, the ECAP inputs and the exception register were not re-assessed; local session records cited by published records were not read; the attempt 1 logs of run 51553389970 were not read.
