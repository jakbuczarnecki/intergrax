# ECS-S5-24 (WB10): preregistration amendment 02 (P6 gates on the merged classifier)

Dated 2026-12-12. Reason: PR #1659 (`609ff979b`) delivered the classification entry for `applications/local_workspace_application/host/source_scope_authority.py` and replaced the discovered inventory with a committed snapshot in `tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py`. This branch merged `origin/development` and took development's version of that file; the item's own entry is dropped. The A2-019 correction is now delivered by #1659. Run 1 and run 2 results stay as recorded; they predate that file.
Amendments 01 and the original preregistration are not edited. This file is fixed by `AMENDMENT_02.sha256`, committed and pushed before any run 3 command.

Run revision rule: the clean committed HEAD of this branch after the amendment commit (merge of `origin/development` at `609ff979b` or later); `git diff origin/development --stat -- intergrax agents applications tests` must show only the negative test in `test_trace_x_p6_restart_resume_directory_prefix.py` (kept: it still proves the exact-path class `A_CANONICAL_RESUME` of the guard and that a sibling file stays `G_UNCLEAR`; #1659's test is generic). Free RAM at least 3 GB; one pytest process; no xdist.

## Probes

- `PT24-C` (A2-019, A5-012): `uv run pytest tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py tests/qualification/trace_x/test_trace_x_p6_restart_resume_directory_prefix.py tests/qualification/trace_x/test_trace_x_p6_nt07_new_file_not_self_inventoried.py -q --tb=line -rs --junitxml=.tmp/proof/ECS-S5-24/run3/junit_p6.xml`. Pass: exit 0, 0 failed; q02, q08, q11 pass (they were the red nodes in run 1). Skips are recorded.
- `PT24-P` repeated as in amendment 01 on the merged revision: `TRACE_X_P6_PASS1=1` and the same 6 files, junit `.tmp/proof/ECS-S5-24/run3/junit_pass1.xml`. Pass: exit 0, manifest written.
- `PT24-P2` repeated: the bundle file alone, variable unset, junit `.tmp/proof/ECS-S5-24/run3/junit_bundle.xml`. Pass: exit 0, 3 passed, 0 skipped.
- DUP-X is not repeated unless the merge changed a file it depends on. Check (recorded in EVIDENCE): `git diff --name-only 0d71b7212 HEAD -- intergrax agents applications tests` and the import closure of `tests/qualification/dup_x` (`_closed_world_inventory.py` imports the TRACE-X P4 production composition registry).
- EBH-7: stays an exact blocker, see the disposition record.
