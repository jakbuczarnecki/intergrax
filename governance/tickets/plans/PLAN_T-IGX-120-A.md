# PLAN T-IGX-120-A - II-W1-01 mechanism and contract inventory (read-only baseline candidate)

Base: `development` @ 3f24b7bdbba173e84004735a81b23fd6ae892cbd. Branch: `ii-w1-01` (worktree `_wt/intergrax/ii-w1-01`).

## Goal

Master plan package II-W1-01 (`governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md:474`): inventory implementation,
contracts, host composition, registered capabilities, tests and existing tickets, with reachability hypotheses and
explicit missing evidence. Architecture requirement II-OPR-01; final acceptance II-AC-01.

Standing of the output: READ-ONLY BASELINE CANDIDATE, the pre GATE-II-ENTRY contribution to that gate. It is not
accepted evidence, not qualification and not package acceptance. ENTRY-W1 is not open, dependencies II-W0-05 and
II-W0-06 are open and no accepted Foundation SHA exists. After ENTRY-W1 the inventory must be re-pinned to the accepted
Foundation SHA and reviewed again.

## Write set

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.csv`
- `governance/tickets/T-IGX-120-A.md`
- `governance/tickets/plans/PLAN_T-IGX-120-A.md`

Read-only: `intergrax/`, `agents/`, `applications/`, `tests/`. Scratch analysis files stay under `.tmp/` (not committed).
Out of scope: product code, tests, scripts, dependencies, environment, W1-02..W1-07 outputs, gate records, register rows.

## Method

1. Scope: pillars II-01..II-12, the logical contracts of architecture section 7.2, II-OPR-01, the wave availability
   lines of master plan section 3.1 (W2..W9) and every master plan package (mapped to rows or to a gap).
2. Location: AST index of top-level classes, functions and module assignments over `intergrax/`, `agents/`,
   `applications/`, `tests/`, `testing_support/`. Absent items: regular-expression search over the non-test Python files
   of the whole index; hit counts and the expression are recorded.
3. Reachability hypothesis per implementation symbol: references are resolved through imports (including re-exports);
   annotations and import statements are not references. From the symbol the references are followed upward through the
   enclosing top-level definition, at most 8 hops, ignoring test modules.
   - WIRED_TO_HOST: a chain ends in a non-test module under `applications/<app>/`.
   - INTERNAL_ONLY: a production reference exists outside the defining module, no such chain.
   - NO_CONSUMER_FOUND: no production reference outside the defining module and no chain.
   - NOT_FOUND: no implementing symbol located within the recorded search scope.
   The result is a static over-approximation. It does not follow string-based registration, dynamic import or runtime
   injection, and a chain does not prove that the path executes or is enabled by a profile. A row takes the best class of
   its implementation symbols; each symbol keeps its own class. Carrier or port symbols are classified separately.
4. Tests: a bounded selection of test modules that reference the row symbols (names suggesting live infrastructure are
   excluded), one pytest process, no network or live provider. Result per row is counted from the JUnit report.
5. Existing tickets and qualification records: whole-word symbol match in `governance/tickets/T-IGX-*.md` and
   `docs/project/maintainers/qualification/**/*.md`. A mention is not evidence.
6. Negative rule (master plan II-W1-01): a class, a test file name or a historical PASS is never treated as reachable
   qualified behavior.

## Reproduction commands

Run from the worktree root in Git Bash; one command at a time. `SHA=3f24b7bdbba173e84004735a81b23fd6ae892cbd`,
`PY=D:/Projekty/intergrax/.venv/Scripts/python.exe`,
`CSV=docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.csv`.

| Purpose | Command |
|---|---|
| Source identity | `git merge-base --is-ancestor $SHA HEAD && git diff --stat $SHA HEAD -- intergrax agents applications tests` (expected: empty) |
| Import resolution | `$PY -c "import intergrax; print(intergrax.__file__)"` (expected: path inside the worktree) |
| Symbol location | `git grep -n -E "^(class\|def\|async def) <Symbol>\b" $SHA -- intergrax agents applications` |
| Consumers | `git grep -n -w <Symbol> $SHA -- intergrax agents applications` |
| Chain hop | `git show $SHA:<file> \| sed -n <line>p` for each hop of the `host_chain` column |
| Absent item | `git grep -n -E "<regex of the row>" $SHA -- intergrax agents applications` (add `-i` where the regex starts with `(?i)`) |
| Test list | `$PY -c "import csv,sys;f=open(sys.argv[1],encoding='utf-8');next(f);print('\n'.join(sorted({t for r in csv.DictReader(f) for t in r['tests_run'].split(';') if t})))" $CSV > .tmp/w1-01-tests.txt` |
| Test run | `$PY -m pytest $(tr -d '\r' < .tmp/w1-01-tests.txt) -q --continue-on-collection-errors` |

## Steps

| # | Session | Action | Tests |
|---|---|---|---|
| 1 | Implementer | Produce the inventory (md + csv), ticket and plan in the worktree. | one targeted pytest run |
| 2 | Reviewer | Read-only review of the diff (`igx-reviewer`). | none |
| 3 | Operator | Decide the `Approved` line on the plan digest after ENTRY-W1; not given by this plan. | `verify_plan_approval` |
| 4 | Auditor | Fresh-session `independent-quality-auditor` reproduces a sample with the commands above. | reproduction table |

## Success gates

1. Every pillar II-01..II-12, every availability line W2..W9, every section 7.2 contract and every master plan package
   has a source-backed row or a precise gap.
2. Every located symbol cites file and line at the pinned SHA; every absent item records its search.
3. Test results come from an actual run with counts; rows not run say NOT_RUN.
4. The diff contains only the write set.
5. `plan_digest`, `verify_ticket_lifecycle` and `check_docs_domain_pairs` results are recorded; plan approval
   verification is expected to fail while no `Approved` line exists.

## Risk and rollback

An incomplete census leads to duplicate implementation: unknowns are marked and the scoped inventory is expanded before
any work is approved on it. Rollback: revert the document delta.

## Stop conditions

- Pinned SHA not an ancestor of HEAD, or product paths differ from it.
- A needed edit outside the write set, or any need for a new environment, vendor, production configuration or secret.
- A request to treat this candidate as accepted evidence, qualification or gate opening.
