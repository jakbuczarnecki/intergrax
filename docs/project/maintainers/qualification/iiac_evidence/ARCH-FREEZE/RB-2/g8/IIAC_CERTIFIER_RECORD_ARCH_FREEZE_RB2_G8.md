# IIAC certifier record - ARCH-FREEZE RB-2 at G8 round (AFS-W7-05-P250)

- Role: certification-governance-agent, certifier_session_id `af5b38df1f95e3317`. New session; it authored none of the audited changes and is not the Session B auditor, the PT-Q02 auditor, the pin delegate or the activation delegate.
- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (1.8a, 1.8b phase C, AFS-W4-02).
- Stage: IIAC-GOV-1, policy IIAC-2026-11-05.1, audited G2 `75879377930b61c29c420ae3ab7aad2db47abc4e` (tree `895bfb5020d92a8e2c7980a1fb78819ed95e0a55`), prior audited G7 `f8085e40f474460bf00fa8cc0357d539f4cecd53`. G2 pinned by the delegate under OD-AF-51 (record OD-AF-74); record OD-AF-75 ratifies the pin and OD-AF-12 for this G2. This record activates nothing.
- Verdict certified: PASS, with the limitations below.

## Auditor artifacts taken over (copied byte-identical; sha256 recomputed at source and after copy)

- Dossier `4ccbcb0dc4437e9a00898e27f89461e28ae44789394f009c7dcfb81871ac8187`
- Findings `15ce42545154c63150b8f7d6a7a051d642735812c61e8f4b2b0dbb2ae28a0f54`
- Handoff record `75d273b38729bb4e542c9559600b6504aadee3e7879cdfd922c0425f34bf0d0a` as taken over. It was bound by the certifier after the auditor's hand-over (AFS-W7-05-P251): the two lines "to be bound by the certifier" now hold `local_2e2df04f-45b2-4ee3-8bba-79fe950ca07e` and `af5b38df1f95e3317`; `diff` against the auditor's file shows only these two lines. sha256 before `75d273b38729bb4e542c9559600b6504aadee3e7879cdfd922c0425f34bf0d0a`, after `3189e708d178f1a7b3bae4df1eb8431ec6ed160b627c90cd993c8cc62cbcdc69`. The other four files are unchanged.
- audit_scope.json `75dcf15442bda7ac3ba0073859ff05f9dec998ea2ea3039fba08fd00d1f7a2db`
- test_matrix.txt `e1ac26cf229f557b1637bf2c01f6a023503467ffeb938a54fdaa9d7984fe5cf2`

The evidence tree is `-text` in `.gitattributes`; the five files hold no CR bytes.

## Checks

1. Binding: OK. The G2 tree equals the value above; G7 is an ancestor of G2; G2 is an ancestor of `development` `f80f04b6e2f3fa568d88cab9bd67560113ca8f0d`; the diff G2..that head holds documents and tests only, no held path.
2. Scope completeness: OK. Own recomputation over `intergrax`, `agents`, `applications`, `scripts`, `.github`, `pyproject.toml`, `uv.lock` (with rename detection): 331 paths (4 added, 34 deleted, 1 renamed, 292 modified); `audited_write_set` has 331 unique entries, no difference in either direction. 28 non-merge commits touch these paths.
3. IIAC authority paths: OK. No change G7..G2 under `scripts/governance`, `.github`, `pyproject.toml`, `uv.lock`, `intergrax/core/plugins` or the protocol document. A search of added lines in `intergrax`, `applications`, `scripts` for lint and type suppressions, `verify=False`, `shell=True`, broad except and tier imports found none.
4. Test matrix: OK. The log tails in the auditor worktree agree with it: (a) 117 passed, 1 skipped; (b) 82 passed; (c) 1 failed, 95 passed (F-G8-01). The exit codes and run SHA are the auditor's statement. The auditor branch `afs-rb2-g8-session-b` points at G2. The certifier ran no tests.
5. Consistency: OK. Dossier, findings and handoff record say PASS; 0 BLOCKER, CRITICAL, MAJOR; 1 MINOR (F-G8-01); 5 INFO, each with evidence.
6. PT-Q02: PASS for this G2, report `PT_Q02_W4_01_AUDIT_a73d15ab3_758793779.md` on `origin/afs-phase-c-records`, sha256 `e705fe9e8b6c672cd4266cd6684235794f04d439a36028aa66aab9b29d2f7778` (recomputed).
7. Role separation: OK with limitation. `aed9407bdd783b333`, `af5b38df1f95e3317` and `local_2e2df04f-45b2-4ee3-8bba-79fe950ca07e` differ. The auditor is neither the PT-Q02 auditor `a6a2e5eaa43e89142` nor the pin delegate `local_c1bf33ea-94f4-4b21-8fdb-e94cbb991fd1`.

## Points weighed (raised by the auditor)

- Launched by the pin delegate: does not break role separation. The pin delegate neither audited nor certifies; no verdict was steered in the artifacts or in the certifier order. It stays a limit of the `process_enforced` level (LIM-launcher).
- No implementer list given: the repository records `local_2e2df04f-45b2-4ee3-8bba-79fe950ca07e` as implementer session of PR 2317 and PR 2330; commits carry no session ids and no full agent list was found. It is bound as `implementation_session_id` (LIM-binding, LIM-commit-attribution). No record found names the auditor or the certifier as an implementer of this delta; this is not proof of absence.
- Not every diff line read: the method is stated exactly in dossier section 2. IIAC-GOV-1 judges authority impact and the replay, and the dossier claims no FRZ row audit. Accepted as LIM-reading. PT-Q02 covers the same delta separately and also did not read every line.

## Known-red register

`known_red_register.v1.json` (57 rows): FIXED 38, PROVEN-ENV 8, OUT 6, PENDING-ENV 5 by `red_class`. No row of class EXPECTED-RED-UNTIL, hence none for AFS-W4-02; KR-08 is FIXED. The AFS-W4-02 requirement that its nodes are green at the post-rebind SHA is not verified here: no rebind exists yet.

F-G8-01 (`test_igx_goal_spec.py::test_real_specification_is_read_deterministically`) was red at G2 and is repaired on `development` by PR 2333 (tests only). The certifier did not run it.

## Manifest and verifiers (own runs, certifier worktree `<W>`)

`<M>` = `docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g8/iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G8.json`, sha256 `a195abc52772993b439fac70bf6ca8960247fef504c64a21ca9c4b6c41ad293a`. The manifest carries no handoff digest, only `handoff_record_path`; after the handoff binding only its `LIM-handoff` text was updated. Both runs below were repeated after that change.

- `uv run python scripts/governance/verify_iiac_audit_manifest.py <M> --require-handoff-template --repo <W>` : exit 0, `verify_iiac_audit_manifest: PASS`.
- `uv run python scripts/governance/verify_iiac_role_separation.py <M> --strict-product-diff --repo <W>` : exit 0, `verify_iiac_role_separation: PASS`.
- Not shown by the validators: audited and audit execution SHAs are equal, so the product write-surface diff was not exercised; neither binds digests to file bytes.
- `verify_iiac_manifest_artifacts.py` and the activation gate were not run; nothing is claimed for them.

## Open for the next step

- The activation record binds the handoff digest after binding (`3189e708...`). The bound record holds both session ids that ACT-N17 of `iiac_activation_gate.py` looks for; the gate itself was not run.
- The publisher must rebind `evidence_publication_sha` and `certification_publication_sha`.

## Limits

- `process_enforced` assurance level; sets no ARCH-FREEZE ladder rung.
- The certifier did not re-audit the product and read no CI results.
