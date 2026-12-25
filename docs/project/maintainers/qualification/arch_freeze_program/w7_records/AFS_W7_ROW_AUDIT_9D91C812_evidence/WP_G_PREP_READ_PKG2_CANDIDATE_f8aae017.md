# Preparation read at the candidate head of repair package 2 (not a verdict)

Item AFS-W7-05-P170, work package WP-G (FRZ-SEC 01..10, FRZ-TEN 01..12).

- Head read: `S = f8aae0177bdcdbaa61a29ed19fac6b20faf94548` (branch `afs-final-repair-package-2`, not merged, not pinned).
- Compared with G2 in force: `G = f8085e40f474460bf00fa8cc0357d539f4cecd53`.
- This read counts for nothing until a verdict is stated at a pinned M3. It changes no row status.
- The candidate head is announced to move again before the pin; that delta is not covered here.

## 1. Facts that by themselves would fail a row of this package at S

None found. Limits of that statement are in section 6.

## 2. Rows rated WOULD FAIL at G2

None in this package.

## 3. All other rows

"Verdict" means the row verdict at `9d91c812`; "G2" means a preparation read at `G`. "Untouched" means no changed path of `G..S` was found to bear on the row.

| Row | Result at G | Result at S | Places read / reason | To confirm at M3 |
|---|---|---|---|---|
| SEC-01 | not read at G2 (verdict: PASS) | WOULD PASS | Touched by the capacity rename: `runtime/capacity/control_plane_governance.py` (tenant resolver names, resource scope string). Renames only in the tenant lines read; no old name is left in product code. | tenant and capacity tests green at M3 |
| SEC-02 | not read at G2 (verdict: PASS) | WOULD PASS | `integrations/_shared` p2..p6: `Optional[SecretsStore]` rewritten as `SecretsStore \| None` (7 sites before and after); secret environment reads reformatted only. | secret tests of the row green at M3 |
| SEC-03 | WOULD PASS | WOULD PASS | Same factory hunks; `providers/observability_backend/*` renames the query parameter `promql` to `query`; no secret moves to another layer in the hunks read. | secret boundary gate at M3 |
| SEC-04 | not read at G2 (verdict: PASS) | WOULD PASS | `applications/lab_application/serving/fastapi_router.py`: the docling health route changes an import and enum name only; no auth change. | auth tests of the row at M3 |
| SEC-05 | not read at G2 (verdict: NOT DETERMINABLE) | untouched: no sandbox or execution isolation path changed | The verdict's reason stands: the Linux substrate replay was not run. It is missing evidence, not a failure found at S. | class E: run the Linux substrate replay at M3 |
| SEC-06 | WOULD PASS | WOULD PASS | `intergrax/core`, `runtime/security`, integration `bootstrap.py` and `factory.py` unchanged. New `registry/web_search_resolution.py` resolves through the existing integration catalog and type-checks the result. New `registry/document_parser_settings_resolution.py` imports the first-party docling provider directly. The two `import_module` / `__import__` sites in changed files exist at G. | SEC-06 test files are `unit` only: run them by name at M3 |
| SEC-07 | not read at G2 (verdict: PASS) | untouched: `SECURITY_ARCHITECTURE.md` and the D1-D8 satellite unchanged | | none beyond the pin |
| SEC-08 | WOULD PASS | WOULD PASS | Web search: `WebSearchExecutor` takes default providers from the catalog (same two slugs, `google_cse` and `bing`, same enable flags, same skip on failure). Docling settings move to a neutral contract with the same environment names and defaults. Observability tool texts no longer name PromQL. | boundary and injection tests of the row at M3 |
| SEC-09 | WOULD PASS | WOULD PASS | `OBSERVABILITY.md` changed; the cited redaction statement is still at line 759. `ARTIFACT_LIFECYCLE.md` and the W3-23 classification unchanged. | retention tests of the row at M3 |
| SEC-10 | not read at G2 (verdict: PASS) | untouched: the responsibility document is unchanged and no new default provider exposure was found | | none beyond the pin |
| TEN-01 | not read at G2 (verdict: PASS) | untouched: no tenant identity contract changed | | |
| TEN-02 | not read at G2 (verdict: PASS) | WOULD PASS | Capacity path passes the tenant through the renamed resolvers; `scaling_wiring.py` keeps `resolved_tenant_id` and adds `provider="celery"`. | capacity tests at M3 |
| TEN-03 | not read at G2 (verdict: PASS) | untouched: no scope derivation changed | | |
| TEN-04 | WOULD PASS | WOULD PASS | Resource scope is now `ecp.tenant:{tenant_id}.worker_pool:{pool_id}`, builder and parser changed together. KV durability enum renamed; the Redis key prefixing statement and code path are unchanged. A stored value with the old scope or enum string would not be accepted; no such value was found in the repository outside seeded test strings. | tenant suites at M3 |
| TEN-05 | not read at G2 (verdict: PASS) | WOULD PASS | Provider selection changed for web search (catalog) and queue depth (explicit provider argument). Neither takes or drops a tenant. | tenant provider binding tests at M3 |
| TEN-06 | not read at G2 (verdict: PASS) | untouched: credential handling changes are annotation and format only | | |
| TEN-07 | not read at G2 (verdict: PASS) | untouched: observability client changes carry no tenant field | | |
| TEN-08 | not read at G2 (verdict: PASS) | WOULD PASS | Redrive binding check moved from `contracts` to `runtime/external_operations/redrive_trusted_effect_bindings.py`; the function body is the same except the helper name, and the set of contract ids needing full physical identity holds the same qualification contract. Both callers import the new location. | redrive tests at M3 |
| TEN-09 | not read at G2 (verdict: PASS) | WOULD PASS | Governed capacity mutation: method, mutation type and policy rule names renamed together; the authorization boundary is not changed in the hunks read. An external policy naming an old action string would no longer match, which denies. | control plane governance tests at M3 |
| TEN-10 | not read at G2 (verdict: PASS) | WOULD PASS | Resource scope parser still raises on an unmatched scope; no default tenant literal in `scheduler.py` or `_shared/p3/configs.py`. | default tenant detector at M3 |
| TEN-11 | not read at G2 (verdict: PASS) | untouched: no extension or plugin tenant path changed | | |
| TEN-12 | not read at G2 (verdict: PASS) | WOULD PASS | `tests/qualification/tenant_x` and the security tests are unchanged between G and S. Static classification (below) has no violation at S. | tenant suites and the delta gate at the new pin |

## 4. Static TENANT-X classification up to S (not a test run)

`classify_delta_paths` over accepted evidence SHA .. `S`, using the unchanged inventory: 1956 changed production paths, 920 with tenant text; 577 inventoried, 208 non-serving, 132 without a tenant surface, 3 removed at the pin; violations: none.

## 5. Fingerprint pins the rows depend on

- `TENANT_X_DELTA_PIN_SHA = ac333eac83a428f0db1f986fe63234cfb826320f` in `tests/qualification/tenant_x/_final_production_delta.py` (FRZ-TEN, above all TEN-12). It names older content of changed production files and has to move with the new pin.
- No other pin under `tests/qualification/tenant_x` was found to name a changed file in a way that fails. The roadmap replay delta helper naming the old redrive contract path belongs to another package.
- `tests/qualification/governance/gr12/catalog.py`, cited by the verdict, changed: renamed capacity entry points and line joins.

## 6. Limits

- No test was run. Green results at S are not claimed.
- Diffs were read by path and by keyword (tenant, secret, auth, provider, import), not every line of the 81 held paths.
- The implementers' statement that the full profile run at S was red in two governance tier jobs (another area) was not checked. M3 evidence needs a green run in any case.
- Excluded parts noted in the verdict (X-1, X-2) stay as they were.
