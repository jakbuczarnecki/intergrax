# Preparation read at G2 f8085e40, second leg (not a verdict)

Item: AFS-W7-05-P148. Package: WP-G. Date: 2026-12-25.
Tree read: `G2` = `f8085e40f474460bf00fa8cc0357d539f4cecd53`, compared with `ac333eac83a428f0db1f986fe63234cfb826320f` (same product tree as `9d91c8120c`).

It counts for nothing until a verdict is stated at a pinned M3. It changes no verdict, register or checklist, and it does not ratify `G2`.

## Part A: FRZ-SEC-06, limits 1 to 3 of the first leg

The row as written: provider and plugin trust admission (digest, attestation) must PASS; the plugin trust model stays mandatory; no untrusted activation (checklist; matrix Appendix B).

| Limit | Answer | Reason | If closed anyway |
|---|---|---|---|
| 1. A host-supplied permissive policy (`forbid_unsigned_or_unqualified=False`) admits unsigned plugins in a strict composition | Would not fail the row | Admission still runs and applies the host's trust policy. The default is fail closed, and no shipped composition supplies the permissive one. ADR-PDC-06 reuses `AgentPackageTrustPolicy`, which has this field. | Refusing it under `wiring_fails_closed` changes a held path |
| 2. `load_entry_point_plugins`, `load_plugin_types`, `register_plugins` apply no admission | Would not fail the row | Exported library helpers that no platform, application or agent code calls. No composed root activates anything through them. | Adding admission or removing them changes a held path |
| 3. `bootstrap_catalogs` and two other functions do not require provenance by default; the recipe in `applications/TIER3_READINESS.md` passes no posture | Would not fail the row | The product callers read pass the posture. The recipe is an example for custom hosts, not a shipped composed root, and names no strict profile. | A posture in the recipe is under `applications/`, so it is in the held path set |

None of the three needs a ruling for my verdict. The answers hold while no shipped caller is added to the helpers of limit 2 and no shipped composition gets the permissive policy of limit 1.

## Part B: rows the delta may disturb

| Row | Verdict at `9d91c812` | Result of this read | Places read | Reason | To confirm at M3 |
|---|---|---|---|---|---|
| FRZ-SEC-03 | PASS | WOULD PASS at this tree | `tool_loop.py` diff; local workspace connected-source wiring and materializer, governed contractor factory diffs; keyword scan of the product delta | The tool loop change only forwards the plugin provenance fields. The secrets store is passed to the connection factory registry as before. No added log or trace line in the delta. The OD-AF-42 limits are unchanged. | The relied nodes pass at M3 (secret gate, secret tools boundary, the tool loop `put_secret` node) |
| FRZ-SEC-08 | PASS | WOULD PASS at this tree | `context_wiring.py`, `tool_loop.py` diffs; `media_resolution.py`, `audio_loader.py`, `video_loader.py`, Whisper and yt-dlp providers | Context discovery got stricter. Media download and transcription are now resolved through the catalog with the same default providers (`yt_dlp`, `whisper`) and the same inputs, so no new data path crosses a provider boundary. A replacing provider goes through plugin admission on a strict root. | The relied nodes pass at M3; re-read if the new G2 changes provider resolution (web search unit) |
| FRZ-SEC-09 | PASS (leg 2) | WOULD PASS at this tree | memory wiring and `memory/resolver/discovery.py` diffs; keyword scan; cited documents | The delta adds no durable data class, artifact store composition, retention or delete path. The cited statements are unchanged from `9d91c812`. The leg 2 bounds stay (no single per-data-class redaction table; D-04 open). | `test_no_strict_production_host_composes_an_artifact_store_without_retention` and the retention nodes pass at M3; X-1 live part stays open |
| FRZ-TEN-04 | PASS (leg 2) | WOULD PASS at this tree | memory, RAG bootstrap and `harness_host_runtime.py` diffs; connected-source host wiring diff; `tests/qualification/tenant_x/_final_production_delta.py` | The changes forward provenance; tenant keys, scopes and tenant bootstrap are unchanged. | The TENANT-X delta pin (now `ac333eac`) is moved to cover M3 (class P), and the delta-scoped gate and the relied tenant nodes pass |

For FRZ-TEN-04 I also classified the range from the accepted TENANT-X evidence SHA to `G2` with the classifier and inventory of the gate (913 tenant-text paths, no violation). This ran in my worktree with its copy of the inventory; `tests/qualification/tenant_x` there is identical to `G2`. It is not a run of the test file.

No open Operator question bears on these five rows.

## What must be re-read at the next G2

The next repair package is not part of this read. Its web search unit resolves providers through the integration catalog (FRZ-SEC-06, FRZ-SEC-08). Any other held path it changes needs the same check.

## Limits of this read

- Static reading; no test file was run. CI results were not used as evidence for these rows.
- The product delta was read for the files that touch these rows' subjects and scanned by keyword elsewhere; it was not read line by line.
- A search of the changed test files by the subjects of the relied tests found only the TENANT-X delta file. Whether a relied node fails under the new fail-closed defaults is shown only by the M3 run.
