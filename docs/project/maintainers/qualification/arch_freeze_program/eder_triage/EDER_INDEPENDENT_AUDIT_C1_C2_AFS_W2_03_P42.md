# EDER independent audit record: C1 and C2 card reading (AFS-W2-03, record P42-A)

## Auditor and revision

- Auditor kind: an independent read-only AI agent, sub-agent `adaa98aec4f336474` ("P31 independent reader" in the source). It is not the author of the audited rows. It read the cards C1 and C2 only; no test was run (not stated otherwise in the source). Its model and prompt are not recorded.
- Audited SHA as given in the source: `85521d1e9` (abbreviated; the source gives no 40-character form). RM = `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`; CR = `docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_a/A2/cert_rows.jsonl`.
- Source: scratch file `P31_RESULT.md` with the input cards `c1.md`, `c2.md` and the later corrected citation list `c2_corrected.jsonl`; these were not tracked before this record. The reader result is reproduced below without changing a verdict.
- This record documents an audit result so that a later register edit can cite it as `independent_audit_ref`. It edits no register row, closes no row and changes no severity, status or count.
- Row ids are `EDER-D-<NNNN>`; the table shows the four digits.

## Counts

| Card | CONFIRMED | REFUSED | Total |
|---|---|---|---|
| C1 | 47 | 12 | 59 |
| C2 | 6 | 75 (10 on substance, 65 wrong citation only) | 81 |
| Total | 53 | 87 | 140 |

## C1 REFUSED (12)

| Row | Verdict | Evidence path:line | Condition or limit |
|---|---|---|---|
| D-0297 | REFUSED | not recorded in the result | they also name IMPL-01 (some PROD-Q, FRZ); survivor 0270 (and 0340) would lose that obligation. Name a survivor carrying it. |
| D-0342 | REFUSED | not recorded in the result | they also name IMPL-01 (some PROD-Q, FRZ); survivor 0270 (and 0340) would lose that obligation. Name a survivor carrying it. |
| D-0346 | REFUSED | not recorded in the result | they also name IMPL-01 (some PROD-Q, FRZ); survivor 0270 (and 0340) would lose that obligation. Name a survivor carrying it. |
| D-0349 | REFUSED | not recorded in the result | they also name IMPL-01 (some PROD-Q, FRZ); survivor 0270 (and 0340) would lose that obligation. Name a survivor carrying it. |
| D-0363 | REFUSED | not recorded in the result | they also name IMPL-01 (some PROD-Q, FRZ); survivor 0270 (and 0340) would lose that obligation. Name a survivor carrying it. |
| D-0365 | REFUSED | not recorded in the result | they also name IMPL-01 (some PROD-Q, FRZ); survivor 0270 (and 0340) would lose that obligation. Name a survivor carrying it. |
| D-0367 | REFUSED | not recorded in the result | they also name IMPL-01 (some PROD-Q, FRZ); survivor 0270 (and 0340) would lose that obligation. Name a survivor carrying it. |
| D-0394 | REFUSED | not recorded in the result | they also name IMPL-01 (some PROD-Q, FRZ); survivor 0270 (and 0340) would lose that obligation. Name a survivor carrying it. |
| D-0396 | REFUSED | not recorded in the result | they also name IMPL-01 (some PROD-Q, FRZ); survivor 0270 (and 0340) would lose that obligation. Name a survivor carrying it. |
| D-0456 | REFUSED | not recorded in the result | document mismatch (dossier PASS_SCOPED vs roadmap READY FOR AUDIT), not covered by 0449/0450 |
| D-0458 | REFUSED | not recorded in the result | document mismatch (dossier PASS_SCOPED vs roadmap READY FOR AUDIT), not covered by 0449/0450 |
| D-0469 | REFUSED | not recorded in the result | second half ("bare ID never appears in the qualification record") not in 0194 |

## C2 REFUSED on substance (10)

| Row | Verdict | Evidence path:line | Condition or limit |
|---|---|---|---|
| D-0018 | REFUSED (substance) | not recorded in the result | closure condition not shown met |
| D-0195 | REFUSED (substance) | not recorded in the result | "historical PASS only", AFS-W7-05 pending |
| D-0241 | REFUSED (substance) | not recorded in the result | relies on pending AFS-W7-05 |
| D-0261 | REFUSED (substance) | RM:2256 | RM:2256 "EXACT_BLOCKERS ONLY" open |
| D-0267 | REFUSED (substance) | RM:2254 | RM:2254, RM:2255 FULL not run (0266 could carry it) |
| D-0356 | REFUSED (substance) | RM:2225 | RM:2225 FULL unrun (AFS-W7-02) |
| D-0511 | REFUSED (substance) | CR:15 | CR:15 unexamined evidence gap |
| D-0543 | REFUSED (substance) | CR:36 | CR:36 children not content-reviewed |
| D-0585 | REFUSED (substance) | RM:586 | RM:586, CR:54 link not examined |
| D-0589 | REFUSED (substance) | W4REC:162 | W4REC:162 missing audit reserved for the Operator |

## C2 REFUSED, wrong citation only (65)

The reader refused these because the citation of the card is wrong, not because the claim is wrong. The result gives the correct line at the audited SHA; the wrong line of the card is not recorded in the result. In the first three groups the file is RM; `CR:` marks `docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_a/A2/cert_rows.jsonl`.

| Row | Verdict | Correct citation at the audited SHA | Condition or limit |
|---|---|---|---|
| D-0187 | REFUSED (citation) | RM:578 | none recorded |
| D-0196 | REFUSED (citation) | RM:566 | none recorded |
| D-0197 | REFUSED (citation) | RM:500, RM:2129 | none recorded |
| D-0198 | REFUSED (citation) | RM:476 | none recorded |
| D-0199 | REFUSED (citation) | RM:476 | none recorded |
| D-0200 | REFUSED (citation) | RM:476 | none recorded |
| D-0235 | REFUSED (citation) | RM:475, RM:478 | none recorded |
| D-0242 | REFUSED (citation) | RM:566 | none recorded |
| D-0243 | REFUSED (citation) | RM:474 | none recorded |
| D-0244 | REFUSED (citation) | RM:566, RM:473 | none recorded |
| D-0245 | REFUSED (citation) | RM:473 | none recorded |
| D-0247 | REFUSED (citation) | RM:472 | none recorded |
| D-0250 | REFUSED (citation) | RM:499, RM:566, RM:475, RM:478 | none recorded |
| D-0251 | REFUSED (citation) | RM:499, RM:458 | none recorded |
| D-0252 | REFUSED (citation) | RM:506, RM:566, RM:478 | none recorded |
| D-0258 | REFUSED (citation) | RM:580-581 | none recorded |
| D-0272 | REFUSED (citation) | RM:567 | none recorded |
| D-0276 | REFUSED (citation) | RM:553 | none recorded |
| D-0283 | REFUSED (citation) | RM:562 | none recorded |
| D-0411 | REFUSED (citation) | RM:450, RM:457 | none recorded |
| D-0414 | REFUSED (citation) | RM:583 | say the e2e verification is unrun and belongs to RM:583 |
| D-0415 | REFUSED (citation) | RM:583 | none recorded |
| D-0416 | REFUSED (citation) | RM:586 | none recorded |
| D-0417 | REFUSED (citation) | RM:586 | none recorded |
| D-0420 | REFUSED (citation) | RM:585 | none recorded |
| D-0421 | REFUSED (citation) | RM:585 | none recorded |
| D-0422 | REFUSED (citation) | RM:585 | none recorded |
| D-0424 | REFUSED (citation) | RM:584 | none recorded |
| D-0426 | REFUSED (citation) | RM:583 | none recorded |
| D-0433 | REFUSED (citation) | RM:566, RM:477 | none recorded |
| D-0434 | REFUSED (citation) | RM:477 | none recorded |
| D-0438 | REFUSED (citation) | RM:566 | none recorded |
| D-0439 | REFUSED (citation) | RM:577 | none recorded |
| D-0451 | REFUSED (citation) | RM:478 | needs better evidence (RM:478 does not mention FRZ-TEN) |
| D-0471 | REFUSED (citation) | RM:1816 | none recorded |
| D-0182 | REFUSED (citation) | RM:2065 | none recorded |
| D-0230 | REFUSED (citation) | RM:2021 | none recorded |
| D-0291 | REFUSED (citation) | RM:2232, RM:582 | none recorded |
| D-0299 | REFUSED (citation) | RM:2212 | none recorded |
| D-0305 | REFUSED (citation) | RM:2190, RM:2193 | none recorded |
| D-0307 | REFUSED (citation) | RM:2194 | none recorded |
| D-0308 | REFUSED (citation) | RM:2192 | none recorded |
| D-0312 | REFUSED (citation) | RM:2190 | none recorded |
| D-0313 | REFUSED (citation) | RM:2195 | none recorded |
| D-0314 | REFUSED (citation) | RM:2215 | none recorded |
| D-0315 | REFUSED (citation) | RM:2216 | none recorded |
| D-0316 | REFUSED (citation) | RM:2217 | none recorded |
| D-0317 | REFUSED (citation) | RM:2218 | none recorded |
| D-0324 | REFUSED (citation) | RM:2214, RM:2213 | none recorded |
| D-0333 | REFUSED (citation) | RM:2202 | none recorded |
| D-0335 | REFUSED (citation) | RM:2200 | none recorded |
| D-0338 | REFUSED (citation) | RM:2200 | none recorded |
| D-0355 | REFUSED (citation) | RM:2199 | none recorded |
| D-0357 | REFUSED (citation) | RM:2225 | none recorded |
| D-0373 | REFUSED (citation) | RM:2219 | none recorded |
| D-0377 | REFUSED (citation) | RM:2221 | none recorded |
| D-0381 | REFUSED (citation) | RM:2226, RM:2224 | none recorded |
| D-0382 | REFUSED (citation) | RM:2223 | none recorded |
| D-0392 | REFUSED (citation) | RM:2228 | none recorded |
| D-0400 | REFUSED (citation) | RM:2235 | none recorded |
| D-0437 | REFUSED (citation) | RM:2013 | none recorded |
| D-0580 | REFUSED (citation) | CR:50, RM:582 | none recorded |
| D-0581 | REFUSED (citation) | CR:49-53 | none recorded |
| D-0586 | REFUSED (citation) | CR:54, RM:586 | none recorded |
| D-0590 | REFUSED (citation) | CR:56, RM:2021 | none recorded |

Note of the reader: the lines RM:450, RM:457, RM:458, RM:499, RM:500, RM:506, RM:553, RM:2129 were known to it only by label; it asked that they be read in full first.

## C1 CONFIRMED (47)

| Row | Verdict | Evidence path:line | Condition or limit |
|---|---|---|---|
| D-0024 | CONFIRMED | not recorded in the result | none recorded |
| D-0025 | CONFIRMED | not recorded in the result | none recorded |
| D-0026 | CONFIRMED | not recorded in the result | none recorded |
| D-0032 | CONFIRMED | not recorded in the result | none recorded |
| D-0033 | CONFIRMED | not recorded in the result | none recorded |
| D-0034 | CONFIRMED | not recorded in the result | none recorded |
| D-0263 | CONFIRMED | not recorded in the result | none recorded |
| D-0277 | CONFIRMED | not recorded in the result | none recorded |
| D-0278 | CONFIRMED | not recorded in the result | none recorded |
| D-0284 | CONFIRMED | not recorded in the result | none recorded |
| D-0288 | CONFIRMED | not recorded in the result | none recorded |
| D-0289 | CONFIRMED | not recorded in the result | none recorded |
| D-0292 | CONFIRMED | not recorded in the result | none recorded |
| D-0295 | CONFIRMED | not recorded in the result | none recorded |
| D-0300 | CONFIRMED | not recorded in the result | none recorded |
| D-0301 | CONFIRMED | not recorded in the result | none recorded |
| D-0302 | CONFIRMED | not recorded in the result | read as the R7-Q rollup (RM:2212, RM:2213, RM:2230) |
| D-0320 | CONFIRMED | not recorded in the result | none recorded |
| D-0321 | CONFIRMED | not recorded in the result | none recorded |
| D-0323 | CONFIRMED | not recorded in the result | none recorded |
| D-0329 | CONFIRMED | not recorded in the result | none recorded |
| D-0360 | CONFIRMED | not recorded in the result | none recorded |
| D-0379 | CONFIRMED | not recorded in the result | none recorded |
| D-0386 | CONFIRMED | not recorded in the result | none recorded |
| D-0388 | CONFIRMED | not recorded in the result | none recorded |
| D-0391 | CONFIRMED | not recorded in the result | none recorded |
| D-0464 | CONFIRMED | not recorded in the result | none recorded |
| D-0465 | CONFIRMED | not recorded in the result | none recorded |
| D-0304 | CONFIRMED | not recorded in the result | none recorded |
| D-0330 | CONFIRMED | not recorded in the result | none recorded |
| D-0347 | CONFIRMED | not recorded in the result | none recorded |
| D-0351 | CONFIRMED | not recorded in the result | none recorded |
| D-0331 | CONFIRMED | not recorded in the result | none recorded |
| D-0369 | CONFIRMED | not recorded in the result | none recorded |
| D-0336 | CONFIRMED | not recorded in the result | none recorded |
| D-0345 | CONFIRMED | not recorded in the result | none recorded |
| D-0352 | CONFIRMED | not recorded in the result | none recorded |
| D-0370 | CONFIRMED | not recorded in the result | none recorded |
| D-0337 | CONFIRMED | not recorded in the result | none recorded |
| D-0353 | CONFIRMED | not recorded in the result | none recorded |
| D-0366 | CONFIRMED | not recorded in the result | none recorded |
| D-0404 | CONFIRMED | not recorded in the result | none recorded |
| D-0406 | CONFIRMED | not recorded in the result | none recorded |
| D-0461 | CONFIRMED | not recorded in the result | none recorded |
| D-0472 | CONFIRMED | not recorded in the result | citation RM:2042 is wrong, correct it first |
| D-0516 | CONFIRMED | not recorded in the result | settle before survivor 0180 closes |
| D-0519 | CONFIRMED | not recorded in the result | none recorded |

## C2 CONFIRMED (6)

| Row | Verdict | Evidence path:line | Condition or limit |
|---|---|---|---|
| D-0306 | CONFIRMED | not recorded in the result | none recorded |
| D-0348 | CONFIRMED | RM:2201 | better citation RM:2201 |
| D-0425 | CONFIRMED | not recorded in the result | none recorded |
| D-0462 | CONFIRMED | not recorded in the result | none recorded |
| D-0547 | CONFIRMED | not recorded in the result | none recorded |
| D-0596 | CONFIRMED | CR:60 | add CR:60 |

## Corrected citation list `c2_corrected.jsonl`

The scratch file lists 50 rows with a path, a SHA (`b21505e3e280d218389ebfc877c97e8ad8c4b536`), a line, a quote and a "why no debt" sentence. It is an input produced after the reading; the result does not say how it was used, and the SHA differs from the audited SHA above. 50 of its ids are among the 65 wrong-citation rows; ids not among them: none. It is not a verdict and is not reproduced here.

## Non-claims

- No row is closed, accepted or re-rated by this record; register.jsonl and every count are unchanged.
- CONFIRMED means the reader agreed with the card text; it is not a statement that a closure condition is met, and the rows keep `needs_independent_audit` as in the register.
- The reader result does not record evidence per CONFIRMED row, the identity of the model, or a SHA in 40-character form.
- Whether the reader wrote any of the audited rows is stated only as "not the author" by the task order of this record; the source does not record it.

## Citation check

Mechanical check at `85521d1e9` (audited SHA as given in the source): the path must exist and every cited line must be in range. Aliases RM, CR, CL, GAP, FRZM, ADD are resolved as stated in the record; a bare file name is resolved only when it is unique in the tree. Line numbers written without a path (":NN") and scratch-file names are not checked. 67 distinct path and line citations were checked.

No broken citation found.
