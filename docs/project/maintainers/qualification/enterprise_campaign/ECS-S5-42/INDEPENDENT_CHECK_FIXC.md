# ECS-S5-42 independent check of FIXC

Written by an AI session that did not author the change; not an external audit.

## Subject

- `git diff b8ef162ed284dcf1725fb8be8c2127b847ab3dfa 424737da299576c2912bbd35c3ab293386c6c17f`; product commit
  `af3f1ae0d08dc9d59880bc7f724b561c1c697886`. These repair findings F1 to F6 of `INDEPENDENT_CHECK_FIXB.md`.
- Checked at `f0c15b6a1f9a334e126415c2bf7896d3067dbbb1`, branch `ecs-s5-42-fixcv`.

## Verdict

CONFIRMED WITH FINDINGS. F1 to F6 are closed within the limits below, and each product repair is held by a test that
fails without it. One finding needs a product change (G1): it does not come from this diff but from the earlier
`SCH2-10` repair, and FIXC met it and covered it in its test with a double.

## F1 to F6

| finding | state | own evidence |
|---|---|---|
| F1 | closed | L4, L6: `principal_type SERVICE`; `hitl approve False approver_identity_not_human` |
| F2 | closed for a key that carries a tenant | L1, L2: 400; a key with a user and no tenant: G3 |
| F3 | closed for search; the ask checks still run under the threshold | e2e file 4 passed; the added search with the threshold off asserts the top hit and fails itself if only one source comes back |
| F4 | closed for `Exception` | S1: registry as before; `BaseException`: G4 |
| F5 | closed | S4: `SkillBundleManifestViolation`, skill restored |
| F6 | closed (comment only, no behaviour change) | Q1, Q2, Q3 still deny, Q4 allows the documented `<kind>:<id>` form |

## Questions

### SERVICE principal (F1)

- The shipped legal host wires only `ApiKeyConfig` (`host/factory.py`); no configuration of it has a human sign-in.
- An application that mounts these routes behind `JwtAuthProvider` would now record a signed-in human as `SERVICE`,
  who cannot approve through `hitl.submit_response`. Before `SCH2-10` such a run had no verified identity and was
  refused too, so nothing that worked before that repair stops working.
- Other readers of the principal type: `hitl` refuses non-`USER`; control-plane mutation approval requires a `USER`
  approver; the collaborative activity publisher authority refuses `USER`, so it would now accept this identity (no
  code of the legal application refers to it). Memory recall keys on the presence of the identity, not on its type.
- The user id is unchanged on the task (L4, L6, HTTP test). `auth_subject` is now set to the same value, so the
  governance principal id is unchanged. The trace was not read back in a run.

### Key without `user_id` (F2)

- The task takes the body user and `canonical_identity` stays `None` (L9). `hitl` and the tools read only the verified
  identity. `runtime_request_to_agent_run` and the UAEP step bridge build an unverified projection from the user id;
  the latter is documented as not governance authority. Sessions are still addressed by that user inside the key's
  tenant, which is what `body_or_context` means. Production requires `context_only` (401, L5).
- The body cannot choose a tenant when the key carries one (L1, L2). The request context takes tenant and user from
  authentication only, not from headers (`middleware/request_context.py`).
- A key with a user and no tenant: the body chooses the tenant (L7), the user conflict is still refused (L8): G3.

### Restore (F4, F5)

- Add plus remove in one bundle: refused and restored (S3, S6). The original exception object goes on unchanged.
- `KeyboardInterrupt` is not caught: partial state stays (S5): G4.
- `skill_ids()` is sorted and unchanged; `list()` returns a restored skill at the end (S6): G4.
- Trimming to the enabled skills still happens after all bundles (S7).

### LKW isolation (F3)

- Workspace: `test_managed_workspace_api.py::test_sync_search_idempotency_and_workspace_isolation` indexes a corpus in
  one workspace and searches the marker from a second workspace of the same tenant: empty result (run, passed).
- Tenant: `test_slack_connected_source_end_to_end.py::test_slack_connected_source_http_to_search_and_ask` shows another
  tenant searching this workspace gets 403 or 404 (run, passed). Ask: `test_ask_tenant_isolation` and
  `test_ask_workspace_isolation_drops_foreign_evidence` (run, passed; the latter stubs the evidence).
- No test found that indexes a corpus of another tenant and shows that a search of one's own workspace never returns
  it: G2. The second workspace in the first test is empty, so it does not show ranking against two indexed corpora.

### The 502 in the new HTTP test

The explanation is right. With the double removed and the exception printed in the router:
`ModuleNotFoundError: No module named 'langchain_ollama'`, then "Provider 'ollama' requires optional dependency group
'rag-langchain-embeddings'", "Embedding failed after retries", `MemoryControlBackendError`, HTTP 502. The double hides
nothing specific to API keys or to the principal type. It does hide a deployment problem: G1.

### Register

- `SCH2-10`: true for what it states. It does not mention G1 or G3.
- `S34-TS-SK-INFO`: true for any `Exception` (G4 for `BaseException`).
- `R-REG6-LKW-E2E`: true, including the stated absence of a foreign corpus.
- New record section: F1 to F6 rows match the code. "43 passed" plus one failure before the double fits the 44 passed
  here. The counts 416 (skills) and 46 (quota files) were not rerun in full.

## Findings

| id | severity | product change | finding | evidence | smallest repair |
|---|---|---|---|---|---|
| G1 | MEDIUM | yes | The legal manifest binds embeddings to `ollama`, but the legal application dependency set (used by its Dockerfile) holds neither `langchain-ollama` nor `ollama`. A verified caller runs memory recall, so every authenticated legal chat in such an install ends in 502. Since `SCH2-10`; before it, no recall ran. Not run in a container. | `uv export --project applications/legal_application`; run `fixcv-cause`; `applications/legal_application/pyproject.toml`, `manifest.py:45` | add `rag-langchain-embeddings` to the legal application dependencies, and hold it with a test of the dependency set |
| G2 | LOW | no, test | No LKW test indexes another tenant's corpus and shows that an own search never returns it. | search of the LKW tests | one search test with two tenants, both indexed |
| G3 | INFO | optional | An authenticated context with a user and no tenant lets the body choose the tenant in `body_or_context` and carries no verified identity. The legal environment settings require a tenant per key, so it needs a custom provider. A bound host tenant would refuse a foreign one (read, not run). | probe L7 | refuse an authenticated context without a tenant |
| G4 | INFO | no | A bundle interrupted by a `BaseException` leaves partial state; a restored skill moves to the end of `list()`. | probes S5, S6; `skills/registry/factory.py` | none needed for a start-up path |

## Runs

Through `scripts/hooks/igx_bounded.py`, one at a time, on Windows.

| run | result |
|---|---|
| `applications/legal_application/tests` | 44 passed |
| LKW managed workspace API, hardening, ask contract | 32 passed |
| LKW cross-provider e2e file | 4 passed |
| LKW Slack end to end | 1 passed |
| skill removal, quota scope kind, register test | 34 passed |
| mutation F1: identity built as before (`USER`) | 3 failed, 9 passed |
| mutation F2: early return without a complete identity | 1 failed, 11 passed |
| mutation F4: no restore on exception | 1 failed, 2 passed |
| mutation F5: own-manifest removals not counted | 1 failed, 2 passed |
| HTTP test without the embedding double (twice, once printing the cause) | 1 failed each, 502 |

F6 is a comment and has no mutation. Every temporary change was restored byte-exact; `git diff --stat` was empty before
this record was added. Probes were direct Python runs with the legal host execution mocked.

## Not checked

- The legal Docker image, any container, and which chat model that image can run.
- PostgreSQL, the COMPAT-X suite, whole tiers, all of `tests/unit/skills`.
- The runtime trace of a legal run read back.
- Which layer of LKW search (retrieval filter or hit mapping) holds the workspace bound; no mutation on LKW.
