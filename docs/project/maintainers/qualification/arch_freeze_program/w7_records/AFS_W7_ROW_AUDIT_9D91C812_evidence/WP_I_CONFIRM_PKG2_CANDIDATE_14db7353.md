# Confirmation of the second repair set at the candidate head (not a verdict)

Item AFS-W7-05-P183, package WP-I (DEBT, REL), 17 rows.
Candidate `S2` = `14db7353cbb8aa74cf25cd76210d3f368e660809` (head of `afs-final-repair-package-2`, pull request 2317;
not merged, not pinned). Compared with `S` = `f8aae0177bdcdbaa61a29ed19fac6b20faf94548`; the delta holds the second
and the third repair set. This read counts for nothing until a verdict at a pinned M3.

Method: `git diff`, `git show`, `git grep`. Two checkers run on an export of `S2` under `.tmp/`:
`check_compatibility_seam_inventory.py` (exit 0, 169 seams) and `check_enterprise_debt_register.py` (exit 0).
No test was run.

## Point 2: facts named at S as failing a row

No repair of these facts is in the delta, and their files are unchanged. Line numbers are those of the earlier file.

| Row | Fact | Still true at S2 | File and line |
|---|---|---|---|
| FRZ-DEBT-03 | F1 `DEBT03-UNRATIFIED-BUNDLE-SHIMS` | yes | `scripts/maintenance/check_compatibility_seam_inventory.py` `SEAM_INVENTORY` (for example line 65); 169 entries |
| FRZ-DEBT-03 | F2 `DEBT03-UNINVENTORIED-SHIMS` | yes | `intergrax/rag/document_loaders/parsers/docling_converter_factory.py:5,14-15`; `docling_server_parser.py:14-15`; `intergrax/websearch/providers/bing_provider.py:4` (same form in `google_cse_provider.py`, `google_places_provider.py`, `reddit_search_provider.py`); `rag/document_loaders/config/document_loader_config.py:13` |

Prep result of FRZ-DEBT-03 at `S2`: **WOULD FAIL**, MEDIUM, closing actions and held path as at `S`. The Operator has
not answered. The list behind F2 stays not complete, as stated at `S`. The delta removes the module-level
`websearch_node` functions (kept "for backward compatibility"); that does not touch F1 or F2.

## Point 3: rows

| Row | Result at S | Result at S2 | Places read | Reason | Confirm at M3 |
|---|---|---|---|---|---|
| FRZ-DEBT-05 | WOULD PASS, needs run | WOULD PASS, needs run | generator diff (known facts 25); residual document "Facts at M3"; `OD-AF-47` ruling 4 | the generator will list `EX-L-10` as `reopen_trigger_occurred`; that trigger and its gaps (overlapping recurrence, one-shot on an authority outage) are what ruling 4 puts out of scope with return conditions, and the document still states that no shipped host configures rules. Not a new fact | the runs named at `S` |
| FRZ-REL-06 | untouched | WOULD PASS | websearch pipeline and resolution diffs | a selected web search provider failure was swallowed and now propagates to the caller; `llm_adapters` unchanged | gate run |
| FRZ-REL-01 | WOULD PASS, needs run | WOULD PASS, needs run | observability log search and websearch diffs | log search posts through the providers' HTTP clients; no timeout or retry line added or removed | the run named at `S` |
| FRZ-DEBT-01, DEBT-06 | WOULD PASS | untouched by S..S2: result at S stands | changed path list | no register or deferred findings change | as at `S` |
| FRZ-DEBT-02, DEBT-04 | NOT DETERMINABLE (O), (P) | untouched by S..S2: result at S stands | changed path list; added lines searched for transitional wording | no Operator answer; no register change | as at `S` |
| FRZ-REL-02 to REL-05, REL-07 to REL-11 | as at S | untouched by S..S2: result at S stands | changed path list; no cited test of this package changed | retry budget, idempotency, cancellation, redrive, admission, capacity and throttling code are not in the delta | as at `S` |

No further fact that by itself fails one of these rows was found in the delta.

## Limits

- Only the delta was read, plus the exception rulings for the `EX-L-10` question; unchanged code was not re-read.
- The observability and websearch behaviour was read in the diff, not executed; the new and rewritten tests of those
  units are not cited by these rows and were not run.
- Generated manifests, the manifest README, the held-path freeze file, the ladder and fingerprint pins were not counted.
