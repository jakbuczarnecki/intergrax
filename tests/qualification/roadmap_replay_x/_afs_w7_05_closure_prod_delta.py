# © Artur Czarnecki. All rights reserved.

"""AFS-W7-05 closure dispositions: the remaining production paths changed since the DUP-X re-pin base.

Each row describes the net change of the path since the re-pin base, or since the older row of the path. The head
of a row is the latest commit that changed the path. The evidence file exercises the module or, for a
documentation-only row, the documented behaviour; it was run on the tree that carries the rows. Path-exact;
not an independent replay and not an independent audit.
"""

from __future__ import annotations

from typing import Final

_H_912DD14FA1: Final[str] = "912dd14fa170bbd776e20941554ac11eba518658"  # AFS-W7-05: record OD-AF-49 and mark the f...
_H_D7CDDF98DA: Final[str] = "d7cddf98da077c05d5e386f3a95ac45e36b28375"  # docs: state that the LKW, Legal and Resea...
_H_09A25096ED: Final[str] = "09a25096ed626f5b3ebc2b0f8f551f34108381ae"  # fix(scaffold): document the tenant in the...
_H_3D6D948890: Final[str] = "3d6d9488909f7a68d79a0511d8b37d51312eefe4"  # Merge runtime and scenario repairs (P3, P...
_H_DB0E0139F4: Final[str] = "db0e0139f47d5052fa247acb4dd2d70c953bf59d"  # AFS-W7-05: refuse host-owned execution ke...
_H_5F15EF377E: Final[str] = "5f15ef377e0a657fb2621f53f8b45c81fd392e5b"  # AFS-W7-05: read caller metadata one way a...
_H_858144CF4C: Final[str] = "858144cf4c8aecb34fefb2c327fd347890318080"  # AFS-W7-05: answer refused task-state clai...
_H_A0C0F4F2A9: Final[str] = "a0c0f4f2a9a1a1d56f0249b28b8abb8ebe33af6a"  # AFS-W7-05: derive agent run identity, hos...
_H_22B82D37A6: Final[str] = "22b82d37a697c44cc608ef3f0d6e4c4af205a0ab"  # AFS-W7-05: bind /runs to the authenticate...
_H_48ECB35FFA: Final[str] = "48ecb35ffaa74f7e3b041e35e9253f23ca9d7cd2"  # AFS-W7-10: bind the lab sandbox tenant wi...
_H_58D0DF9895: Final[str] = "58d0df9895813143e742fe9b4add1874e8c4508d"  # AFS-W7-10: answer the lab refusal with 40...
_H_EDC05ED05F: Final[str] = "edc05ed05f64884d48916dc7f581fc574a527e7a"  # Merge tenant gaps into the joint package
_H_A22387F89A: Final[str] = "a22387f89abb4d1585d4b216b0aec76cb1220bdc"  # chore(legal): keep the CRLF line endings ...
_H_D61A2F21E1: Final[str] = "d61a2f21e14c5d85d6f0e0d7dc716992cfaeddb1"  # test: marker search of the Slack connecte...
_H_3715E736FE: Final[str] = "3715e736fef7f3f53b488271edaa7884a86a1fda"  # test: back the source candidate intake wo...
_H_19419EF153: Final[str] = "19419ef153069e893baf0278da44fb0d996ec9c4"  # test: make the connected source fake LLM ...
_H_273621A996: Final[str] = "273621a996a951d25ba47af35759bab7b106b50b"  # fix(lab): route mock agents on the canoni...
_H_52590F4FE3: Final[str] = "52590f4fe3b62f6b44a6e8af3a07b8d472b184f8"  # fix: typed retrieval trust seam and platf...
_H_1F03BF8ADC: Final[str] = "1f03bf8adca745641c9b20739fd9899dfcc0afb3"  # fix: replace getattr/setattr calls with t...
_H_5DC24FD828: Final[str] = "5dc24fd8285b7f7a4bc5790109d67cd2d69b923b"  # fix(lkw): reach collaborative work throug...
_H_FC44932D4A: Final[str] = "fc44932d4add56d34446d2aa12f96babff5820db"  # fix(collaborative-work): make scoped refe...
_H_06387DF5D6: Final[str] = "06387df5d6ad0eced45be0ea53a71e5cd38c5419"  # fix(cli): take the product catalog module...
_H_FCF6743849: Final[str] = "fcf6743849f01996b9bb06708bf44ba6aadd4dea"  # AFS-W7-05: refuse an answer before its re...
_H_9A172B9A79: Final[str] = "9a172b9a79db571271d69393217f494c2d3fc5d4"  # fix(document-store): stage partition batc...
_H_74337DB7A2: Final[str] = "74337db7a2daa247c36a7651b3d55a2ccb99e87b"  # fix(integrations): keep the provider id o...
_H_6659CFC744: Final[str] = "6659cfc744b294d2099068dabb473fff2e95e057"  # fix(integrations): export the arangodb, n...
_H_F29167EF62: Final[str] = "f29167ef62256b44491e748a0c12a98661e4855a"  # fix(postgresql): obtain the driver wire c...
_H_4BAD16023D: Final[str] = "4bad16023da2d843bc20a852ba411c64e3cb8459"  # fix(qdrant): type the distance label para...
_H_3985A4325C: Final[str] = "3985a4325cb95e7e94a709e10e9cb4c1d1fdaba3"  # fix(kafka): fail a publish the broker rej...
_H_B5D07FABFB: Final[str] = "b5d07fabfb39e2ab20faf05a4e001e3cc82c90a1"  # AFS-W7-05: commit a Kafka offset only aft...
_H_EC7D72081F: Final[str] = "ec7d72081ff2879307fa04fad485a5e1414c9341"  # AFS-W7-05: settle unusable handler result...
_H_B54D2562F4: Final[str] = "b54d2562f432a02fc5f628dbd1705428c9366f37"  # AFS-W7-05: separate task failures from re...
_H_271CECEF4C: Final[str] = "271cecef4cb5d458de013545e9dbc7b985aad3d1"  # AFS-W7-05: hold on deployment conditions,...
_H_5508B7B932: Final[str] = "5508b7b932e848f70a6a3b627952732d021aef20"  # fix(queueing): keep a peer's ledger claim...
_H_0DFD0AEC2A: Final[str] = "0dfd0aec2a4c91a4162aa1e6440e72316ca00eda"  # fix(vpi): probe CUDA through the platform...
_H_88D3B89810: Final[str] = "88d3b8981026f87c4992d4f7b7dc88e6039c8b6a"  # AFS-W7-10: refuse a sandbox session to a ...
_H_012401BCF7: Final[str] = "012401bcf71d8d1e3798e511cfbd7680c902ad33"  # AFS-W7-10: apply the sandbox tenant rule ...
_H_5AAA4F56B7: Final[str] = "5aaa4f56b7826bab9b5c127db09fcfe28ba1060e"  # docs(tools): name the runtime tool invoke...
_H_163E2082C8: Final[str] = "163e2082c8ec0640df0b0991a7549c3f515751ae"  # AFS-W7-10: keep shadow workspaces and lab...
_H_10E92D61C2: Final[str] = "10e92d61c228b3dc3a8ba96d589f280800b4287c"  # fix(applications): run the package gate m...
_H_4A99D142F3: Final[str] = "4a99d142f32ed69fa125ca1341617d969b8aa79b"  # fix(websearch): drop title control charac...
_H_E52681CD7A: Final[str] = "e52681cd7ae0ddc298913a147e5f2efd3018b65a"  # fix: publish the escalation event in the ...
_H_18FF416DA5: Final[str] = "18ff416da596dcb03e30d957c539cce38866a8f4"  # fix(hitl): let the same approver repeat a...
_H_7F1BB9865C: Final[str] = "7f1bb9865c6c4dad9bca258f3eae258698fb6204"  # fix: refuse a repeated answer to a human ...
_H_EE936C2AA9: Final[str] = "ee936c2aa9d0d966f1570fbf33b69c1edc0fd2ea"  # AFS-W7-05: make a refused late answer a p...
_H_6750C54641: Final[str] = "6750c546413400484930554e80914251f2b94979"  # AFS-W7-05: resolve every answer to a paus...
_H_57A4B66A21: Final[str] = "57a4b66a214318a0e4c16e2beefbe8770f7ddcdc"  # refactor(autonomous-work): move recovery ...
_H_E3F3B16B2F: Final[str] = "e3f3b16b2ff66d84d3bea10ab8d571c7df6cfa48"  # fix: give eight PDC-touched modules witho...

_H_158F400850: Final[str] = "158f400850518cb3740a3559792d05c4eefd7add"  # AFS-W7-05: import the caller metadata...
_H_5F88E81103: Final[str] = (
    "5f88e81103c763a67e129d7e631173c4264def99"  # ECS-S5-42-P31; allowed as a P53 head, so not listed below
)
_H_7E32996249: Final[str] = "7e329962494b8576aea733ab18b2f23e149117d5"  # fix: keep sandbox session reattachm...

# A path settled by EC03 changed again after the settlement and RP5 heads: exactly this path may carry one row at
# exactly this commit (see scoped_prod_delta_disposition_violations).
AFS_W7_SETTLED_LAB_ROUTER_PATH: Final[str] = "intergrax/scaffold/canonical_host_templates.py"
AFS_W7_SETTLED_LAB_ROUTER_HEAD: Final[str] = _H_158F400850

AFS_W7_CLOSURE_QUALIFICATION_HEADS: Final[frozenset[str]] = frozenset(
    {
        _H_912DD14FA1,
        _H_D7CDDF98DA,
        _H_09A25096ED,
        _H_3D6D948890,
        _H_DB0E0139F4,
        _H_5F15EF377E,
        _H_858144CF4C,
        _H_A0C0F4F2A9,
        _H_22B82D37A6,
        _H_48ECB35FFA,
        _H_58D0DF9895,
        _H_EDC05ED05F,
        _H_A22387F89A,
        _H_D61A2F21E1,
        _H_3715E736FE,
        _H_19419EF153,
        _H_273621A996,
        _H_52590F4FE3,
        _H_1F03BF8ADC,
        _H_5DC24FD828,
        _H_FC44932D4A,
        _H_06387DF5D6,
        _H_FCF6743849,
        _H_9A172B9A79,
        _H_74337DB7A2,
        _H_6659CFC744,
        _H_F29167EF62,
        _H_4BAD16023D,
        _H_3985A4325C,
        _H_B5D07FABFB,
        _H_EC7D72081F,
        _H_B54D2562F4,
        _H_271CECEF4C,
        _H_5508B7B932,
        _H_0DFD0AEC2A,
        _H_88D3B89810,
        _H_012401BCF7,
        _H_5AAA4F56B7,
        _H_163E2082C8,
        _H_10E92D61C2,
        _H_4A99D142F3,
        _H_E52681CD7A,
        _H_18FF416DA5,
        _H_7F1BB9865C,
        _H_EE936C2AA9,
        _H_6750C54641,
        _H_57A4B66A21,
        _H_E3F3B16B2F,
        _H_158F400850,
        _H_7E32996249,
    }
)

AFS_W7_CLOSURE_PROD_DELTA_ROWS: Final[tuple[tuple[str, str, str, str], ...]] = (
    (
        _H_912DD14FA1,
        "applications/legal_application/README.md",
        "AFS-W7-05 closure 912dd14fa1: documentation only: states that the host is refused at activation "
        "today (OD-AF-49 limitation) and marks older live results as dated records",
        "tests/unit/applications/test_reference_launcher_trust_admission_enforced.py",
    ),
    (
        _H_D7CDDF98DA,
        "applications/legal_application/docs/BUILD_AND_DEPLOY.md",
        "AFS-W7-05 closure d7cddf98da: documentation only: states that the host is refused at activation "
        "today (OD-AF-49 limitation) and marks older live results as dated records",
        "tests/unit/applications/test_reference_launcher_trust_admission_enforced.py",
    ),
    (
        _H_D7CDDF98DA,
        "applications/legal_application/host/README.md",
        "AFS-W7-05 closure d7cddf98da: documentation only: states that the host is refused at activation "
        "today (OD-AF-49 limitation) and marks older live results as dated records",
        "tests/unit/applications/test_reference_launcher_trust_admission_enforced.py",
    ),
    (
        _H_912DD14FA1,
        "applications/local_workspace_application/README.md",
        "AFS-W7-05 closure 912dd14fa1: documentation only: states that the host is refused at activation "
        "today (OD-AF-49 limitation) and marks older live results as dated records",
        "tests/unit/applications/test_reference_launcher_trust_admission_enforced.py",
    ),
    (
        _H_D7CDDF98DA,
        "applications/local_workspace_application/docs/BUILD_AND_DEPLOY.md",
        "AFS-W7-05 closure d7cddf98da: documentation only: states that the host is refused at activation "
        "today (OD-AF-49 limitation) and marks older live results as dated records",
        "tests/unit/applications/test_reference_launcher_trust_admission_enforced.py",
    ),
    (
        _H_D7CDDF98DA,
        "applications/local_workspace_application/docs/product/QUICKSTART.md",
        "AFS-W7-05 closure d7cddf98da: documentation only: states that the host is refused at activation "
        "today (OD-AF-49 limitation) and marks older live results as dated records",
        "tests/unit/applications/test_reference_launcher_trust_admission_enforced.py",
    ),
    (
        _H_D7CDDF98DA,
        "applications/local_workspace_application/docs/product/USER_JOURNEY.md",
        "AFS-W7-05 closure d7cddf98da: documentation only: states that the host is refused at activation "
        "today (OD-AF-49 limitation) and marks older live results as dated records",
        "tests/unit/applications/test_reference_launcher_trust_admission_enforced.py",
    ),
    (
        _H_D7CDDF98DA,
        "applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md",
        "AFS-W7-05 closure d7cddf98da: documentation only: states that the host is refused at activation "
        "today (OD-AF-49 limitation) and marks older live results as dated records",
        "tests/unit/applications/test_reference_launcher_trust_admission_enforced.py",
    ),
    (
        _H_D7CDDF98DA,
        "applications/research_application/docs/BUILD_AND_DEPLOY.md",
        "AFS-W7-05 closure d7cddf98da: documentation only: states that the host is refused at activation "
        "today (OD-AF-49 limitation) and marks older live results as dated records",
        "tests/unit/applications/test_reference_launcher_trust_admission_enforced.py",
    ),
    (
        _H_912DD14FA1,
        "applications/USAGE.md",
        "AFS-W7-05 closure 912dd14fa1: documentation only: states that the host is refused at activation "
        "today (OD-AF-49 limitation) and marks older live results as dated records",
        "tests/unit/applications/test_reference_launcher_trust_admission_enforced.py",
    ),
    (
        _H_D7CDDF98DA,
        "applications/local_workspace_application/docs/README.md",
        "AFS-W7-05 closure d7cddf98da: documentation only: marks the live verification record as dated and "
        "older than the current code",
        "tests/unit/applications/test_reference_launcher_trust_admission_enforced.py",
    ),
    (
        _H_912DD14FA1,
        "applications/research_application/README.md",
        "AFS-W7-05 closure 912dd14fa1: documentation only: states that the host is refused at activation "
        "today (OD-AF-49 limitation), that the reference launcher requires composed trust admission and that "
        "the run request names tenant_id and user_id",
        "tests/unit/applications/test_reference_launcher_trust_admission_enforced.py",
    ),
    (
        _H_09A25096ED,
        "applications/README.md",
        "AFS-W7-05 closure 09a25096ed: the laboratory run request in the documentation (and in the generator "
        "of it) names tenant_id",
        "tests/unit/applications/test_scaffold_application.py",
    ),
    (
        _H_09A25096ED,
        "intergrax/scaffold/build_deploy_doc.py",
        "AFS-W7-05 closure 09a25096ed: the laboratory run request in the documentation (and in the generator "
        "of it) names tenant_id",
        "tests/unit/applications/test_scaffold_application.py",
    ),
    (
        _H_3D6D948890,
        "applications/lab_application/README.md",
        "AFS-W7-05 closure 3d6d948890: documentation only: the lab README names run-keyed debug traces and "
        "the tenant of the lab host",
        "tests/unit/applications/test_afs_w7_10_lab_run_tenant.py",
    ),
    (
        _H_DB0E0139F4,
        "applications/attestation_demo/serving/fastapi_router.py",
        "AFS-W7-05 closure db0e0139f4: the route refuses caller metadata that claims host-owned execution "
        "keys (typed refusal, answered 422) instead of copying it into the task; accepted requests are built "
        "as before",
        "tests/unit/applications/test_caller_metadata_ingress_refusal.py",
    ),
    (
        _H_DB0E0139F4,
        "applications/dispute_sim_application/serving/fastapi_router.py",
        "AFS-W7-05 closure db0e0139f4: the route refuses caller metadata that claims host-owned execution "
        "keys (typed refusal, answered 422) instead of copying it into the task; accepted requests are built "
        "as before",
        "tests/unit/applications/test_caller_metadata_ingress_refusal.py",
    ),
    (
        _H_DB0E0139F4,
        "applications/governed_contractor_application/serving/fastapi_router.py",
        "AFS-W7-05 closure db0e0139f4: the route refuses caller metadata that claims host-owned execution "
        "keys (typed refusal, answered 422) instead of copying it into the task; accepted requests are built "
        "as before",
        "tests/unit/applications/test_caller_metadata_ingress_refusal.py",
    ),
    (
        _H_DB0E0139F4,
        "applications/intergrax_assistant_application/serving/fastapi_router.py",
        "AFS-W7-05 closure db0e0139f4: the route refuses caller metadata that claims host-owned execution "
        "keys (typed refusal, answered 422) instead of copying it into the task; accepted requests are built "
        "as before",
        "tests/unit/applications/test_caller_metadata_ingress_refusal.py",
    ),
    (
        _H_DB0E0139F4,
        "applications/poc_template_application/serving/fastapi_router.py",
        "AFS-W7-05 closure db0e0139f4: the route refuses caller metadata that claims host-owned execution "
        "keys (typed refusal, answered 422) instead of copying it into the task; accepted requests are built "
        "as before",
        "tests/unit/applications/test_caller_metadata_ingress_refusal.py",
    ),
    (
        _H_DB0E0139F4,
        "applications/local_workspace_application/serving/fastapi_router.py",
        "AFS-W7-05 closure db0e0139f4: the route refuses caller metadata that claims host-owned execution "
        "keys (typed refusal, answered 422) instead of copying it into the task; accepted requests are built "
        "as before",
        "tests/unit/applications/test_caller_metadata_ingress_refusal.py",
    ),
    (
        _H_DB0E0139F4,
        "applications/legal_application/serving/runtime_bridge.py",
        "AFS-W7-05 closure db0e0139f4: both chat mappers refuse host-owned execution keys in caller metadata; "
        "the rest is annotation and import modernisation",
        "tests/unit/applications/test_caller_metadata_ingress_refusal.py",
    ),
    (
        _H_DB0E0139F4,
        "intergrax/applications/harness/lab_fastapi.py",
        "AFS-W7-05 closure db0e0139f4: the harness routes refuse host-owned keys in caller metadata and "
        "answer a refused task-state claim with 422",
        "tests/unit/applications/test_caller_metadata_ingress_refusal.py",
    ),
    (
        _H_DB0E0139F4,
        "intergrax/runtime/interactions/adapter_contract.py",
        "AFS-W7-05 closure db0e0139f4: inbound_to_task refuses host-owned execution keys in interaction "
        "metadata; annotations modernised",
        "tests/unit/applications/test_caller_metadata_ingress_refusal.py",
    ),
    (
        _H_5F15EF377E,
        "intergrax/runtime/interactions/adapters/lab_json_adapter.py",
        "AFS-W7-05 closure 5f15ef377e: caller metadata is read one way and a non-object shape is refused; "
        "annotations modernised",
        "tests/unit/applications/test_caller_metadata_ingress_refusal.py",
    ),
    (
        _H_5F15EF377E,
        "intergrax/runtime/interactions/adapters/slash_command_adapter.py",
        "AFS-W7-05 closure 5f15ef377e: caller metadata is read one way and a non-object shape is refused; "
        "annotations modernised",
        "tests/unit/applications/test_caller_metadata_ingress_refusal.py",
    ),
    (
        _H_5F15EF377E,
        "intergrax/runtime/interactions/adapters/teams_activity_adapter.py",
        "AFS-W7-05 closure 5f15ef377e: caller metadata is read one way and a non-object shape is refused; "
        "annotations modernised",
        "tests/unit/applications/test_caller_metadata_ingress_refusal.py",
    ),
    (
        _H_858144CF4C,
        "intergrax/runtime/interactions/router.py",
        "AFS-W7-05 closure 858144cf4c: a refused task-state claim is re-raised to the shared handler and "
        "answered 422 (INV-27); other failures are handled as before",
        "tests/unit/runtime/human/test_inv27_untrusted_intake_runtime_state.py",
    ),
    (
        _H_858144CF4C,
        "intergrax/fastapi_core/errors/untrusted_task_state.py",
        "AFS-W7-05 closure 858144cf4c: a refused task-state claim is re-raised to the shared handler and "
        "answered 422 (INV-27); other failures are handled as before",
        "tests/unit/runtime/human/test_inv27_untrusted_intake_runtime_state.py",
    ),
    (
        _H_858144CF4C,
        "intergrax/fastapi_core/app_factory.py",
        "AFS-W7-05 closure 858144cf4c: a refused task-state claim is re-raised to the shared handler and "
        "answered 422 (INV-27); other failures are handled as before",
        "tests/unit/runtime/human/test_inv27_untrusted_intake_runtime_state.py",
    ),
    (
        _H_858144CF4C,
        "intergrax/debug/app.py",
        "AFS-W7-05 closure 858144cf4c: a refused task-state claim is re-raised to the shared handler and "
        "answered 422 (INV-27); other failures are handled as before",
        "tests/unit/runtime/human/test_inv27_untrusted_intake_runtime_state.py",
    ),
    (
        _H_DB0E0139F4,
        "intergrax/runtime/hooks/parity.py",
        "AFS-W7-05 closure db0e0139f4: the hook coverage table now declares BEFORE_LLM_INFERENCE as NOT_WIRED "
        "(a corrected declaration)",
        "tests/unit/runtime/hooks/test_hook_parity_b06.py",
    ),
    (
        _H_A0C0F4F2A9,
        "intergrax/runtime/task/task.py",
        "AFS-W7-05 closure a0c0f4f2a9: Task keeps its own task_id and run_id over metadata, and "
        "human_approved is set only from runtime-owned approval evidence "
        "(HumanPauseCoordinator.is_approval_granted), still never under a REJECT or ESCALATE verdict: a "
        "caller APPROVE verdict or a resumed flag alone no longer sets it, so a request rebuilt from an old "
        "stored task can differ (INV-27). Replay: no replay L2 test or fixture grants approval through caller"
        " metadata; the STATE-X tests that touch human_approved require its rejection "
        "(state_x/_r3_r4_qualification_tests.py, _r4_r1_restore_consumer_convergence_tests.py); the "
        "22fbc0e837 logs were not re-run on this change",
        "tests/unit/runtime/human/test_inv27_untrusted_intake_runtime_state.py",
    ),
    (
        _H_5F15EF377E,
        "intergrax/runtime/task/task_metadata_bridge.py",
        "AFS-W7-05 closure 5f15ef377e: one reading of caller metadata that refuses host-owned keys and "
        "runtime-owned task-state claims (UntrustedTaskStateError); annotations modernised; a stored task "
        "snapshot whose runtime state exists only in metadata and claims governance or checkpoint state is "
        "now refused on reload, typed runtime fields stay authoritative. Replay: no test under "
        "tests/qualification calls hydrate_task_from_metadata or task_from_execution_request, and no replay "
        "L2 test or fixture grants approval through caller metadata",
        "tests/unit/runtime/human/test_inv27_untrusted_intake_runtime_state.py",
    ),
    (
        _H_5F15EF377E,
        "intergrax/runtime/task/task_run_bridge.py",
        "AFS-W7-05 closure 5f15ef377e: a task built from a payload must match the authenticated tenant and "
        "user (TaskIdentityMismatchError) and its metadata must be an object; an empty tenant or user is "
        "refused too (before, only the tenant was compared, and only under a background identity), so an "
        "older payload can fail when read again. Replay: no test under tests/qualification calls "
        "task_from_execution_request; whether recorded qualification values contain an empty tenant or user "
        "was not reviewed",
        "tests/unit/api/fastapi_core/runs/test_runs_tenant_binding.py",
    ),
    (
        _H_5F15EF377E,
        "intergrax/fastapi_core/runs/router.py",
        "AFS-W7-05 closure 5f15ef377e: /runs is bound to the authenticated caller: the payload identity must "
        "match, the owner tenant is recorded and read back, another tenant gets 404, and untrusted task or "
        "metadata claims are refused; cancelling a run that can no longer be cancelled now answers 409. "
        "Replay: no state_x or control_planes qualification test calls the /runs cancel route",
        "tests/unit/api/fastapi_core/runs/test_runs_tenant_binding.py",
    ),
    (
        _H_22B82D37A6,
        "intergrax/fastapi_core/runs/default_service.py",
        "AFS-W7-05 closure 22b82d37a6: /runs is bound to the authenticated caller: the payload identity must "
        "match, the owner tenant is recorded and read back, another tenant gets 404, and untrusted task or "
        "metadata claims are refused",
        "tests/unit/api/fastapi_core/runs/test_runs_tenant_binding.py",
    ),
    (
        _H_22B82D37A6,
        "intergrax/fastapi_core/runs/service.py",
        "AFS-W7-05 closure 22b82d37a6: /runs is bound to the authenticated caller: the payload identity must "
        "match, the owner tenant is recorded and read back, another tenant gets 404, and untrusted task or "
        "metadata claims are refused",
        "tests/unit/api/fastapi_core/runs/test_runs_tenant_binding.py",
    ),
    (
        _H_22B82D37A6,
        "intergrax/fastapi_core/runs/store_base.py",
        "AFS-W7-05 closure 22b82d37a6: /runs is bound to the authenticated caller: the payload identity must "
        "match, the owner tenant is recorded and read back, another tenant gets 404, and untrusted task or "
        "metadata claims are refused",
        "tests/unit/api/fastapi_core/runs/test_runs_tenant_binding.py",
    ),
    (
        _H_22B82D37A6,
        "intergrax/fastapi_core/runs/store_memory.py",
        "AFS-W7-05 closure 22b82d37a6: /runs is bound to the authenticated caller: the payload identity must "
        "match, the owner tenant is recorded and read back, another tenant gets 404, and untrusted task or "
        "metadata claims are refused",
        "tests/unit/api/fastapi_core/runs/test_runs_tenant_binding.py",
    ),
    (
        _H_22B82D37A6,
        "intergrax/fastapi_core/runs/store_runtime.py",
        "AFS-W7-05 closure 22b82d37a6: /runs is bound to the authenticated caller: the payload identity must "
        "match, the owner tenant is recorded and read back, another tenant gets 404, and untrusted task or "
        "metadata claims are refused",
        "tests/unit/api/fastapi_core/runs/test_runs_tenant_binding.py",
    ),
    (
        _H_22B82D37A6,
        "applications/legal_application/tests/host/test_legal_runs_tenant_binding.py",
        "AFS-W7-05 closure 22b82d37a6: new test of the legal host: /runs is bound to the authenticated tenant and user",
        "applications/legal_application/tests/host/test_legal_runs_tenant_binding.py",
    ),
    (
        _H_48ECB35FFA,
        "applications/lab_application/host/run_tenant_gate.py",
        "AFS-W7-05 closure 48ecb35ffa: AFS-W7-10: a lab host that names a sandbox tenant runs only that "
        "tenant's tasks (403 otherwise), binds its sandbox session to it and refuses a blank tenant setting",
        "tests/unit/applications/test_afs_w7_10_lab_run_tenant.py",
    ),
    (
        _H_58D0DF9895,
        "applications/lab_application/host/factory.py",
        "AFS-W7-05 closure 58d0df9895: AFS-W7-10: a lab host that names a sandbox tenant runs only that "
        "tenant's tasks (403 otherwise), binds its sandbox session to it and refuses a blank tenant setting",
        "tests/unit/applications/test_afs_w7_10_lab_run_tenant.py",
    ),
    (
        _H_48ECB35FFA,
        "applications/lab_application/host/settings.py",
        "AFS-W7-05 closure 48ecb35ffa: AFS-W7-10: a lab host that names a sandbox tenant runs only that "
        "tenant's tasks (403 otherwise), binds its sandbox session to it and refuses a blank tenant setting",
        "tests/unit/applications/test_afs_w7_10_lab_run_tenant.py",
    ),
    (
        _H_EDC05ED05F,
        "applications/lab_application/serving/fastapi_router.py",
        "AFS-W7-05 closure edc05ed05f: AFS-W7-10: a lab host that names a sandbox tenant runs only that "
        "tenant's tasks (403 otherwise), binds its sandbox session to it and refuses a blank tenant setting",
        "tests/unit/applications/test_afs_w7_10_lab_run_tenant.py",
    ),
    (
        _H_48ECB35FFA,
        "applications/lab_application/host/wiring.py",
        "AFS-W7-05 closure 48ecb35ffa: AFS-W7-10: the lab sandbox session is opened under the configured "
        "tenant; host composition is otherwise unchanged",
        "tests/unit/applications/test_afs_w7_10_lab_sandbox_tenant.py",
    ),
    (
        _H_48ECB35FFA,
        "intergrax/applications/_shared/environment_wiring.py",
        "AFS-W7-05 closure 48ecb35ffa: AFS-W7-10: the lab sandbox session is opened under the configured "
        "tenant; host composition is otherwise unchanged",
        "tests/unit/applications/test_afs_w7_10_lab_sandbox_tenant.py",
    ),
    (
        _H_48ECB35FFA,
        "intergrax/applications/_shared/harness_host_runtime.py",
        "AFS-W7-05 closure 48ecb35ffa: AFS-W7-10: the lab sandbox session is opened under the configured "
        "tenant; host composition is otherwise unchanged",
        "tests/unit/applications/test_afs_w7_10_lab_sandbox_tenant.py",
    ),
    (
        _H_A22387F89A,
        "applications/legal_application/host/wiring.py",
        "AFS-W7-05 closure a22387f89a: legal skills are enabled from the settings profile only with their "
        "tools and required skills (a skill left out is logged) instead of the whole legal bundle",
        "tests/unit/applications/test_legal_host_skill_selection.py",
    ),
    (
        _H_D61A2F21E1,
        "applications/local_workspace_application/tests/workspaces/test_slack_connected_source_end_to_end.py",
        "AFS-W7-05 closure d61a2f21e1: test only: the marker search returns no unrelated message; the rest is "
        "formatting",
        "applications/local_workspace_application/tests/workspaces/test_slack_connected_source_end_to_end.py",
    ),
    (
        _H_3715E736FE,
        "applications/local_workspace_application/tests/workspaces/test_source_candidate_intake.py",
        "AFS-W7-05 closure 3715e736fe: test only: the intake worker is backed by a durable document store",
        "applications/local_workspace_application/tests/workspaces/test_source_candidate_intake.py",
    ),
    (
        _H_19419EF153,
        "applications/local_workspace_application/tests/_vendor_knowledge_e2e_plugin.py",
        "AFS-W7-05 closure 19419ef153: test support only: the fake LLM cites the evidence item that holds the "
        "expected answer",
        "applications/local_workspace_application/tests/workspaces/test_slack_connected_source_end_to_end.py",
    ),
    (
        _H_A0C0F4F2A9,
        "intergrax/agents/authoring/acp_run.py",
        "AFS-W7-05 closure a0c0f4f2a9: agent run identity, task and run ids and the request scope come from "
        "the typed request, never from caller metadata, and a host context is accepted only as an "
        "ACPSessionHostContext object: a plain dict in metadata is ignored (before, it was validated into a "
        "host context). a0c0f4f2a9 REVERSES an assertion inside the recorded STATE-X pass at 22fbc0e837: "
        "state_x/_r3_r5_r1_r1_qualification_tests.py q05 asserted `host is not None` and now asserts `host is"
        " None`; its other assertions (metadata cannot select a checkpoint store) are unchanged. The "
        "historical log does not cover the new behaviour: the suite is to be re-run at the named "
        "qualification head and the run recorded there (command, SHA, result, log digest) before AFS-W6-04 is"
        " audited; no such run is recorded yet (STATE-X)",
        "tests/unit/agents/test_runtime_request_bridge_caller_metadata.py",
    ),
    (
        _H_A0C0F4F2A9,
        "intergrax/agents/authoring/runtime_tool_helpers.py",
        "AFS-W7-05 closure a0c0f4f2a9: agent run identity, host context, task and run ids and the request "
        "scope come from the typed request, never from caller metadata; the rest of the diff is import "
        "ordering and line wrapping",
        "tests/unit/agents/test_runtime_request_bridge_caller_metadata.py",
    ),
    (
        _H_A0C0F4F2A9,
        "intergrax/agents/run_environment.py",
        "AFS-W7-05 closure a0c0f4f2a9: render_namespace_template no longer lets caller metadata override the "
        "tenant_id, user_id, agent_id, org_id or session_id placeholders, so a rendered namespace name can "
        "differ for a caller that set them in metadata; the rest of the diff is import ordering and line "
        "wrapping. Replay: no test under tests/qualification calls render_namespace_template",
        "tests/unit/agents/test_runtime_request_bridge_caller_metadata.py",
    ),
    (
        _H_A0C0F4F2A9,
        "intergrax/runtime/nexus/agents/runtime_request_bridge.py",
        "AFS-W7-05 closure a0c0f4f2a9: user_id comes from the typed request and principal_type and "
        "auth_subject are no longer read from metadata; task_id and run_id in metadata are overwritten with "
        "the typed ids instead of only defaulted; a host context entry that is not an ACPSessionHostContext "
        "object is removed. Replay: no replay L2 test or fixture reads principal fields from metadata. "
        "a0c0f4f2a9 REVERSES an assertion inside the recorded STATE-X pass at 22fbc0e837: "
        "state_x/_r3_r5_r1_r1_qualification_tests.py q05 asserted `host is not None` and now asserts `host is"
        " None`; its other assertions (metadata cannot select a checkpoint store) are unchanged. The "
        "historical log does not cover the new behaviour: the suite is to be re-run at the named "
        "qualification head and the run recorded there (command, SHA, result, log digest) before AFS-W6-04 is"
        " audited; no such run is recorded yet (STATE-X)",
        "tests/unit/agents/test_runtime_request_bridge_caller_metadata.py",
    ),
    (
        _H_A0C0F4F2A9,
        "intergrax/runtime/nexus/context/uaep_assemble.py",
        "AFS-W7-05 closure a0c0f4f2a9: run_id, task_id and user_id come from the typed request instead of "
        'request metadata (user_id was metadata user_id or the literal "user"). Replay: replay L2 tests that '
        "put run_id or user_id in request metadata do not compare them with the typed fields, so no recorded "
        "evidence depends on metadata overriding them",
        "tests/unit/runtime/nexus/test_ecs_x_prodv_r3_posture_and_run_identity.py",
    ),
    (
        _H_A0C0F4F2A9,
        "intergrax/applications/_shared/runtime_config_bridge.py",
        "AFS-W7-05 closure a0c0f4f2a9: the run id in the config metadata and the adaptive routing_key (canary"
        " routing) come from request.run_id instead of metadata run_id or the session id, so the chosen route"
        " can differ. Replay: no replay L2 test or fixture reads the routing key from metadata",
        "tests/unit/runtime/nexus/test_ecs_x_prodv_r3_posture_and_run_identity.py",
    ),
    (
        _H_A0C0F4F2A9,
        "intergrax/runtime/attestation/boundary_emitter.py",
        "AFS-W7-05 closure a0c0f4f2a9: the boundary event takes task_id from the typed request instead of "
        "request metadata; before, it was metadata task_id, else the session id, so a recorded attestation of"
        " the same request can carry another task_id. Replay: no replay L2 test or fixture reads attestation "
        "task_id from metadata; the named evidence test does not assert task_id, so the claim rests on the "
        "absence of an L2 reader of that field",
        "tests/unit/runtime/attestation/test_boundary_emitter.py",
    ),
    (
        _H_273621A996,
        "agents/lab/mock_agents.py",
        "AFS-W7-05 closure 273621a996: the lab mock agents route on the canonical task envelope",
        "tests/unit/agents/test_lab_mock_agents_routing.py",
    ),
    (
        _H_52590F4FE3,
        "intergrax/agents/authoring/stub_llm.py",
        "AFS-W7-05 closure 52590f4fe3: AFS-W7-05 P11: a scaffolded agent mixes in OfflineStubHost so it can "
        "run on a host before a provider is chosen; the stub adapter itself is unchanged",
        "tests/unit/scaffold/test_acp_pattern_scaffold.py",
    ),
    (
        _H_52590F4FE3,
        "intergrax/scaffold/new_agent.py",
        "AFS-W7-05 closure 52590f4fe3: AFS-W7-05 P11: a scaffolded agent mixes in OfflineStubHost so it can "
        "run on a host before a provider is chosen; the stub adapter itself is unchanged",
        "tests/unit/scaffold/test_acp_pattern_scaffold.py",
    ),
    (
        _H_52590F4FE3,
        "intergrax/runtime/architecture/retrieval_security.py",
        "AFS-W7-05 closure 52590f4fe3: retrieval trust is taken from an explicit source_trust_score signal, "
        "never from relevance: an invalid value counts as 0 and a missing one is marked for review without "
        "quarantine (behaviour change of the filter); the same input can now select other chunks. Replay: no "
        "replay L2 log or golden file records a trust decision, but the recorded pass of the EBH-2G-R1 gate "
        "(tests/unit/rag/retrieval/test_ebh_2g_r1_retrieval_contract_typing_gate.py) at 22fbc0e837 required "
        "the property `score` and the gate now requires `source_trust_score`. The historical log does not "
        "cover the new behaviour: the suite is to be re-run at the named qualification head and the run "
        "recorded there (command, SHA, result, log digest) before AFS-W6-04 is audited; no such run is "
        "recorded yet (EBH-2G-R1)",
        "tests/unit/runtime/architecture/test_retrieval_security_wiring.py",
    ),
    (
        _H_52590F4FE3,
        "intergrax/runtime/architecture/retrieval_security_wiring.py",
        "AFS-W7-05 closure 52590f4fe3: retrieval trust is taken from an explicit source_trust_score signal, "
        "never from relevance: an invalid value counts as 0 and a missing one is marked for review without "
        "quarantine (behaviour change of the filter); the same input can now select other chunks. Replay: no "
        "replay L2 log or golden file records a trust decision, but the recorded pass of the EBH-2G-R1 gate "
        "(tests/unit/rag/retrieval/test_ebh_2g_r1_retrieval_contract_typing_gate.py) at 22fbc0e837 required "
        "the property `score` and the gate now requires `source_trust_score`. The historical log does not "
        "cover the new behaviour: the suite is to be re-run at the named qualification head and the run "
        "recorded there (command, SHA, result, log digest) before AFS-W6-04 is audited; no such run is "
        "recorded yet (EBH-2G-R1)",
        "tests/unit/runtime/architecture/test_retrieval_security_wiring.py",
    ),
    (
        _H_52590F4FE3,
        "intergrax/runtime/nexus/context/context_builder.py",
        "AFS-W7-05 closure 52590f4fe3: retrieval trust is taken from an explicit source_trust_score signal, "
        "never from relevance: an invalid value counts as 0 and a missing one is marked for review without "
        "quarantine (behaviour change of the filter); the same input can now select other chunks. Replay: no "
        "replay L2 log or golden file records a trust decision, but the recorded pass of the EBH-2G-R1 gate "
        "(tests/unit/rag/retrieval/test_ebh_2g_r1_retrieval_contract_typing_gate.py) at 22fbc0e837 required "
        "the property `score` and the gate now requires `source_trust_score`. The historical log does not "
        "cover the new behaviour: the suite is to be re-run at the named qualification head and the run "
        "recorded there (command, SHA, result, log digest) before AFS-W6-04 is audited; no such run is "
        "recorded yet (EBH-2G-R1)",
        "tests/unit/runtime/architecture/test_retrieval_security_wiring.py",
    ),
    (
        _H_52590F4FE3,
        "intergrax/rag/retrieval/retrieval_result.py",
        "AFS-W7-05 closure 52590f4fe3: retrieval trust is taken from an explicit source_trust_score signal, "
        "never from relevance: an invalid value counts as 0 and a missing one is marked for review without "
        "quarantine (behaviour change of the filter); the same input can now select other chunks. Replay: no "
        "replay L2 log or golden file records a trust decision, but the recorded pass of the EBH-2G-R1 gate "
        "(tests/unit/rag/retrieval/test_ebh_2g_r1_retrieval_contract_typing_gate.py) at 22fbc0e837 required "
        "the property `score` and the gate now requires `source_trust_score`. The historical log does not "
        "cover the new behaviour: the suite is to be re-run at the named qualification head and the run "
        "recorded there (command, SHA, result, log digest) before AFS-W6-04 is audited; no such run is "
        "recorded yet (EBH-2G-R1)",
        "tests/unit/runtime/architecture/test_retrieval_security_wiring.py",
    ),
    (
        _H_1F03BF8ADC,
        "intergrax/applications/_shared/collaborative_operation_governance_provisioning.py",
        "AFS-W7-05 closure 1f03bf8adc: the operation-governance rows are written by one shared composition "
        "module (so Tier-3 does not import the Collaborative Work implementation); LKW keeps its error name "
        "as an alias",
        "applications/local_workspace_application/tests/host/test_lkw_host_indexing_governance_wiring.py",
    ),
    (
        _H_5DC24FD828,
        "applications/local_workspace_application/host/indexing_governance.py",
        "AFS-W7-05 closure 5dc24fd828: the operation-governance rows are written by one shared composition "
        "module (so Tier-3 does not import the Collaborative Work implementation); LKW keeps its error name "
        "as an alias",
        "applications/local_workspace_application/tests/host/test_lkw_host_indexing_governance_wiring.py",
    ),
    (
        _H_5DC24FD828,
        "applications/local_workspace_application/host/host_runtime_composition.py",
        "AFS-W7-05 closure 5dc24fd828: the operation-governance rows are written by one shared composition "
        "module (so Tier-3 does not import the Collaborative Work implementation); LKW keeps its error name "
        "as an alias",
        "applications/local_workspace_application/tests/host/test_lkw_host_indexing_governance_wiring.py",
    ),
    (
        _H_FC44932D4A,
        "intergrax/collaborative_work/repository.py",
        "AFS-W7-05 closure fc44932d4a: the scoped reference read models are immutable typed models with the "
        "same validation rules",
        "tests/unit/collaborative_work/test_cw_mp5f_b4_collaborative_work_reference_read.py",
    ),
    (
        _H_06387DF5D6,
        "intergrax/applications/cli/apps.py",
        "AFS-W7-05 closure 06387df5d6: the CLI takes the product catalog module from the repository "
        "declaration (import-allowlisted) and fails with a clear error when none is registered",
        "tests/unit/applications/test_product_catalog_cli.py",
    ),
    (
        _H_06387DF5D6,
        "intergrax/applications/cli/envs.py",
        "AFS-W7-05 closure 06387df5d6: the CLI takes the product catalog module from the repository "
        "declaration (import-allowlisted) and fails with a clear error when none is registered",
        "tests/unit/applications/test_product_catalog_cli.py",
    ),
    (
        _H_06387DF5D6,
        "intergrax/applications/cli/doctor_diff_app.py",
        "AFS-W7-05 closure 06387df5d6: the CLI takes the product catalog module from the repository "
        "declaration (import-allowlisted) and fails with a clear error when none is registered",
        "tests/unit/applications/test_product_catalog_cli.py",
    ),
    (
        _H_06387DF5D6,
        "intergrax/applications/cli/doctor_health_app.py",
        "AFS-W7-05 closure 06387df5d6: the CLI takes the product catalog module from the repository "
        "declaration (import-allowlisted) and fails with a clear error when none is registered",
        "tests/unit/applications/test_product_catalog_cli.py",
    ),
    (
        _H_06387DF5D6,
        "intergrax/applications/cli/product_catalog.py",
        "AFS-W7-05 closure 06387df5d6: the CLI takes the product catalog module from the repository "
        "declaration (import-allowlisted) and fails with a clear error when none is registered",
        "tests/unit/applications/test_product_catalog_cli.py",
    ),
    (
        _H_FCF6743849,
        "intergrax/applications/_shared/harness_task_routes.py",
        "AFS-W7-05 closure fcf6743849: a refused or unusable human answer is a plain refusal (422 or 409), "
        "registered with the metadata refusal handler; caller metadata claiming host-owned keys is refused",
        "tests/unit/runtime/human/test_afs_w7_05_late_approval_routes.py",
    ),
    (
        _H_FCF6743849,
        "intergrax/debug/router.py",
        "AFS-W7-05 closure fcf6743849: debug routes resolve the tenant from the authenticated principal (fail "
        "closed when authority is required), read runtime events through the events package, resolve paused "
        "answers canonically and import http_auth instead of intergrax.applications",
        "tests/unit/debug/test_wf_debug_tenant_authority.py",
    ),
    (
        _H_9A172B9A79,
        "intergrax/integrations/_shared/in_memory_document_store.py",
        "AFS-W7-05 closure 9a172b9a79: a partition batch is staged in an overlay and applied on success "
        "instead of copying the whole store",
        "tests/unit/integrations/test_in_memory_document_store_partition_batch.py",
    ),
    (
        _H_74337DB7A2,
        "intergrax/integrations/_shared/speech_integration_bridge.py",
        "AFS-W7-05 closure 74337db7a2: a contract-based speech integration keeps its own provider id in tool wiring",
        "tests/unit/applications/test_p6_integration_tool_wiring.py",
    ),
    (
        _H_6659CFC744,
        "intergrax/integrations/providers/graph_store/arangodb/__init__.py",
        "AFS-W7-05 closure 6659cfc744: the graph store package exports its contract symbols lazily",
        "tests/unit/integrations/providers/test_provider_category_contract_migration.py",
    ),
    (
        _H_6659CFC744,
        "intergrax/integrations/providers/graph_store/neptune/__init__.py",
        "AFS-W7-05 closure 6659cfc744: the graph store package exports its contract symbols lazily",
        "tests/unit/integrations/providers/test_provider_category_contract_migration.py",
    ),
    (
        _H_6659CFC744,
        "intergrax/integrations/providers/graph_store/orientdb/__init__.py",
        "AFS-W7-05 closure 6659cfc744: the graph store package exports its contract symbols lazily",
        "tests/unit/integrations/providers/test_provider_category_contract_migration.py",
    ),
    (
        _H_F29167EF62,
        "intergrax/integrations/providers/relational_store/postgresql/session.py",
        "AFS-W7-05 closure f29167ef62: the driver wire constants are obtained through the lazy psycopg import",
        "tests/unit/integrations/providers/relational_store/test_postgresql_bounded_fetch.py",
    ),
    (
        _H_4BAD16023D,
        "intergrax/integrations/providers/vector_store/qdrant/index_administration.py",
        "AFS-W7-05 closure 4bad16023d: the distance label parameter is typed; behaviour is unchanged",
        "tests/unit/integrations/providers/vector_store/test_qdrant_index_administration.py",
    ),
    (
        _H_3985A4325C,
        "intergrax/queueing/contracts/message_producer.py",
        "AFS-W7-05 closure 3985a4325c: a publish returns only when the broker confirmed it; a refused record "
        "raises MessageRejectedError",
        "tests/unit/queueing/test_afs_w7_05_kafka_producer_delivery.py",
    ),
    (
        _H_3985A4325C,
        "intergrax/queueing/providers/kafka/confluent_kafka_message_producer.py",
        "AFS-W7-05 closure 3985a4325c: a publish returns only when the broker confirmed it; a refused record "
        "raises MessageRejectedError",
        "tests/unit/queueing/test_afs_w7_05_kafka_producer_delivery.py",
    ),
    (
        _H_B5D07FABFB,
        "intergrax/queueing/providers/kafka/confluent_kafka_message_consumer.py",
        "AFS-W7-05 closure b5d07fabfb: transient broker errors are reported as no message within a grace "
        "period; other errors still raise",
        "tests/unit/queueing/test_confluent_kafka_consumer_transient_poll.py",
    ),
    (
        _H_EC7D72081F,
        "intergrax/queueing/providers/broker_worker_base.py",
        "AFS-W7-05 closure ec7d72081f: the Kafka worker commits an offset only after the outcome is recorded; "
        "handler faults, unusable results and ledger entries are settled as failures and redeliverable faults "
        "are not committed",
        "tests/unit/queueing/test_afs_w7_05_kafka_offset_commit.py",
    ),
    (
        _H_B54D2562F4,
        "intergrax/queueing/providers/kafka/kafka_delivery.py",
        "AFS-W7-05 closure b54d2562f4: the Kafka worker commits an offset only after the outcome is recorded; "
        "handler faults, unusable results and ledger entries are settled as failures and redeliverable faults "
        "are not committed",
        "tests/unit/queueing/test_afs_w7_05_kafka_offset_commit.py",
    ),
    (
        _H_3985A4325C,
        "intergrax/queueing/providers/kafka/kafka_worker.py",
        "AFS-W7-05 closure 3985a4325c: the Kafka worker commits an offset only after the outcome is recorded;"
        " handler faults, unusable results and ledger entries are settled as failures and redeliverable "
        "faults are not committed; the one commit without a recorded outcome is a message that cannot be "
        "decoded or names no tenant and task. Replay: no test under tests/qualification drives KafkaWorker, "
        "so no recorded evidence contains its commit order",
        "tests/unit/queueing/test_afs_w7_05_kafka_offset_commit.py",
    ),
    (
        _H_EC7D72081F,
        "intergrax/queueing/worker/execution.py",
        "AFS-W7-05 closure ec7d72081f: the Kafka worker commits an offset only after the outcome is recorded; "
        "handler faults, unusable results and ledger entries are settled as failures and redeliverable faults "
        "are not committed",
        "tests/unit/queueing/test_afs_w7_05_kafka_offset_commit.py",
    ),
    (
        _H_B54D2562F4,
        "intergrax/queueing/worker/registry.py",
        "AFS-W7-05 closure b54d2562f4: the Kafka worker commits an offset only after the outcome is recorded; "
        "handler faults, unusable results and ledger entries are settled as failures and redeliverable faults "
        "are not committed",
        "tests/unit/queueing/test_afs_w7_05_kafka_offset_commit.py",
    ),
    (
        _H_EC7D72081F,
        "intergrax/contracts/idempotency_store.py",
        "AFS-W7-05 closure ec7d72081f: an unreadable stored ledger record raises the permanent "
        "IdempotencyStoredRecordUnreadableError, so it is not run again without reconciliation; readable "
        "records are read as before",
        "tests/unit/queueing/test_afs_w7_05_kafka_offset_commit.py",
    ),
    (
        _H_EC7D72081F,
        "intergrax/distributed/providers/redis_idempotency_store.py",
        "AFS-W7-05 closure ec7d72081f: an unreadable stored ledger record raises the permanent "
        "IdempotencyStoredRecordUnreadableError, so it is not run again without reconciliation; readable "
        "records are read as before",
        "tests/unit/queueing/test_afs_w7_05_kafka_offset_commit.py",
    ),
    (
        _H_EC7D72081F,
        "intergrax/runtime/tools/sqlite_idempotency_store.py",
        "AFS-W7-05 closure ec7d72081f: an unreadable stored ledger record raises the permanent "
        "IdempotencyStoredRecordUnreadableError, so it is not run again without reconciliation; readable "
        "records are read as before",
        "tests/unit/queueing/test_afs_w7_05_kafka_offset_commit.py",
    ),
    (
        _H_271CECEF4C,
        "intergrax/queueing/task_index.py",
        "AFS-W7-05 closure 271cecef4c: a bad stored timestamp no longer fails later writes; such a record is "
        "kept by purge",
        "tests/unit/queueing/test_task_index.py",
    ),
    (
        _H_5508B7B932,
        "intergrax/queueing/providers/document_store/document_store_task_queue.py",
        "AFS-W7-05 closure 5508b7b932: AFS-W7-10: one idempotency key is bound to one task id across queue "
        "instances; a peer's claim is kept",
        "tests/unit/queueing/test_afs_w7_10_idempotency_claim.py",
    ),
    (
        _H_EC7D72081F,
        "intergrax/runtime/execution/execution_terminal/persistence.py",
        "AFS-W7-05 closure ec7d72081f: an invalid stored run_id raises the typed ExecutionTerminalError",
        "tests/unit/runtime/background_execution/test_p0c7a_background_terminal_durability.py",
    ),
    (
        _H_271CECEF4C,
        "intergrax/runtime/execution/attempt_lifecycle/persistence.py",
        "AFS-W7-05 closure 271cecef4c: the invalid transition reason error no longer chains the ValueError; "
        "the error type is unchanged",
        "tests/conformance/runtime/durability/test_attempt_lifecycle.py",
    ),
    (
        _H_0DFD0AEC2A,
        "intergrax/rag/embedding/providers/device_availability.py",
        "AFS-W7-05 closure 0dfd0aec2a: new CUDA availability probe in the embedding layer (replaces a direct "
        "torch import by its caller)",
        "tests/unit/rag/embedding/test_device_availability.py",
    ),
    (
        _H_88D3B89810,
        "intergrax/runtime/sandbox/session_tenant.py",
        "AFS-W7-05 closure 88d3b89810: AFS-W7-10 (EX-D4-04): a sandbox or CodeCraft session serves only a run "
        "of its own tenant; a missing or different tenant is refused",
        "tests/unit/tools/providers/sandbox/test_afs_w7_10_sandbox_run_tenant.py",
    ),
    (
        _H_88D3B89810,
        "intergrax/runtime/codecraft/ownership.py",
        "AFS-W7-05 closure 88d3b89810: AFS-W7-10 (EX-D4-04): a sandbox or CodeCraft session serves only a run "
        "of its own tenant; a missing or different tenant is refused",
        "tests/unit/tools/providers/sandbox/test_afs_w7_10_sandbox_run_tenant.py",
    ),
    (
        _H_88D3B89810,
        "intergrax/tools/core/run_tenant_handler.py",
        "AFS-W7-05 closure 88d3b89810: AFS-W7-10 (EX-D4-04): a sandbox or CodeCraft session serves only a run "
        "of its own tenant; a missing or different tenant is refused",
        "tests/unit/tools/providers/sandbox/test_afs_w7_10_sandbox_run_tenant.py",
    ),
    (
        _H_88D3B89810,
        "intergrax/tools/providers/codecraft/handlers.py",
        "AFS-W7-05 closure 88d3b89810: AFS-W7-10 (EX-D4-04): a sandbox or CodeCraft session serves only a run "
        "of its own tenant; a missing or different tenant is refused",
        "tests/unit/tools/providers/sandbox/test_afs_w7_10_sandbox_run_tenant.py",
    ),
    (
        _H_012401BCF7,
        "intergrax/tools/providers/sandbox/USAGE.md",
        "AFS-W7-05 closure 012401bcf7: AFS-W7-10 (EX-D4-04): a sandbox or CodeCraft session serves only a run "
        "of its own tenant; a missing or different tenant is refused",
        "tests/unit/tools/providers/sandbox/test_afs_w7_10_sandbox_run_tenant.py",
    ),
    (
        _H_88D3B89810,
        "intergrax/tools/providers/sandbox/_session.py",
        "AFS-W7-05 closure 88d3b89810: AFS-W7-10 (EX-D4-04): a sandbox or CodeCraft session serves only a run "
        "of its own tenant; a missing or different tenant is refused",
        "tests/unit/tools/providers/sandbox/test_afs_w7_10_sandbox_run_tenant.py",
    ),
    (
        _H_88D3B89810,
        "intergrax/tools/providers/sandbox/extended_handlers.py",
        "AFS-W7-05 closure 88d3b89810: AFS-W7-10 (EX-D4-04): a sandbox or CodeCraft session serves only a run "
        "of its own tenant; a missing or different tenant is refused",
        "tests/unit/tools/providers/sandbox/test_afs_w7_10_sandbox_run_tenant.py",
    ),
    (
        _H_88D3B89810,
        "intergrax/tools/providers/sandbox/extended_service.py",
        "AFS-W7-05 closure 88d3b89810: AFS-W7-10 (EX-D4-04): a sandbox or CodeCraft session serves only a run "
        "of its own tenant; a missing or different tenant is refused",
        "tests/unit/tools/providers/sandbox/test_afs_w7_10_sandbox_run_tenant.py",
    ),
    (
        _H_88D3B89810,
        "intergrax/tools/providers/sandbox/handlers.py",
        "AFS-W7-05 closure 88d3b89810: AFS-W7-10 (EX-D4-04): a sandbox or CodeCraft session serves only a run "
        "of its own tenant; a missing or different tenant is refused",
        "tests/unit/tools/providers/sandbox/test_afs_w7_10_sandbox_run_tenant.py",
    ),
    (
        _H_88D3B89810,
        "intergrax/tools/providers/sandbox/service.py",
        "AFS-W7-05 closure 88d3b89810: AFS-W7-10 (EX-D4-04): a sandbox or CodeCraft session serves only a run "
        "of its own tenant; a missing or different tenant is refused",
        "tests/unit/tools/providers/sandbox/test_afs_w7_10_sandbox_run_tenant.py",
    ),
    (
        _H_88D3B89810,
        "intergrax/runtime/nexus/tools/invoker.py",
        "AFS-W7-05 closure 88d3b89810: AFS-W7-10 (EX-D4-04): a sandbox or CodeCraft session serves only a run "
        "of its own tenant; a missing or different tenant is refused",
        "tests/unit/tools/providers/sandbox/test_afs_w7_10_sandbox_run_tenant.py",
    ),
    (
        _H_5AAA4F56B7,
        "intergrax/tools/execution_models.py",
        "AFS-W7-05 closure 5aaa4f56b7: AFS-W7-10 (EX-D4-04): a sandbox or CodeCraft session serves only a run "
        "of its own tenant; a missing or different tenant is refused",
        "tests/unit/tools/providers/sandbox/test_afs_w7_10_sandbox_run_tenant.py",
    ),
    (
        _H_88D3B89810,
        "intergrax/tools/registry/wiring.py",
        "AFS-W7-05 closure 88d3b89810: net change since the re-pin base is only the new run_tenant_id field "
        "(tenant of the current run, not the host tenant_id; sandbox sessions refuse without it); the other "
        "wiring changes belong to the period of the older row. Replay: no test under tests/qualification "
        "names run_tenant_id",
        "tests/unit/tools/test_document_store_surface_wiring.py",
    ),
    (
        _H_88D3B89810,
        "intergrax/runtime/codecraft/autonomous_work_adapter.py",
        "AFS-W7-05 closure 88d3b89810: AFS-W7-10: the CodeCraft orchestrator of autonomous work runs under "
        "the request's tenant",
        "tests/unit/runtime/codecraft/test_autonomous_work_adapter.py",
    ),
    (
        _H_012401BCF7,
        "intergrax/runtime/sandbox/manager.py",
        "AFS-W7-05 closure 012401bcf7: AFS-W7-10: sandbox sessions are keyed by (tenant, task) and rollup and "
        "cleanup refuse a session or shadow workspace of another tenant",
        "tests/unit/runtime/nexus/orchestration/test_afs_w7_10_orchestration_sandbox_tenant.py",
    ),
    (
        _H_163E2082C8,
        "intergrax/runtime/nexus/orchestration/workspace_cleanup.py",
        "AFS-W7-05 closure 163e2082c8: AFS-W7-10: sandbox sessions are keyed by (tenant, task) and rollup and "
        "cleanup refuse a session or shadow workspace of another tenant",
        "tests/unit/runtime/nexus/orchestration/test_afs_w7_10_orchestration_sandbox_tenant.py",
    ),
    (
        _H_163E2082C8,
        "intergrax/runtime/nexus/orchestration/run_artifact_bundle_builder.py",
        "AFS-W7-05 closure 163e2082c8: AFS-W7-10: sandbox sessions are keyed by (tenant, task) and rollup and "
        "cleanup refuse a session or shadow workspace of another tenant",
        "tests/unit/runtime/nexus/orchestration/test_afs_w7_10_orchestration_sandbox_tenant.py",
    ),
    (
        _H_163E2082C8,
        "intergrax/runtime/workspace/manager.py",
        "AFS-W7-05 closure 163e2082c8: AFS-W7-10: shadow workspaces are keyed by (tenant, task) instead of a "
        "joined string",
        "tests/unit/runtime/nexus/orchestration/test_afs_w7_10_orchestration_shadow_tenant.py",
    ),
    (
        _H_10E92D61C2,
        "intergrax/applications/_shared/package_wiring.py",
        "AFS-W7-05 closure 10e92d61c2: the package gate memory qualification runs on its own worker thread so "
        "it works inside a running event loop",
        "tests/unit/applications/test_package_wiring.py",
    ),
    (
        _H_4A99D142F3,
        "intergrax/websearch/capture/service.py",
        "AFS-W7-05 closure 4a99d142f3: title control characters are removed independently of the parser "
        "version; asyncio.TimeoutError is spelled TimeoutError",
        "tests/unit/websearch/capture/test_capture_service.py",
    ),
    (
        _H_E52681CD7A,
        "intergrax/runtime/nexus/orchestration/hitl_runner.py",
        "AFS-W7-05 closure e52681cd7a: the escalation event is published in the interrupt handling phase "
        "instead of the human approval phase, the phase event_catalog.py already declares for "
        "INTERRUPT_ESCALATED; events recorded before carry the old phase. Replay: no replay L2 test asserts "
        "the old phase, and no test under tests/qualification names INTERRUPT_ESCALATED",
        "tests/unit/runtime/human/test_afs_w7_05_late_approval_routes.py",
    ),
    (
        _H_18FF416DA5,
        "intergrax/runtime/nexus/orchestration/intake_runner.py",
        "AFS-W7-05 closure 18ff416da5: an answer to a paused task is admitted and claimed canonically before "
        "the resume is announced; repeated, unusable or terminal answers are refused without ending the task "
        "(INV-27); the answer is admitted and claimed before the resume is announced, so the order of events "
        "changes and a refused answer publishes no resume or terminal event. Replay: no replay L2 test "
        "asserts the old announcement order; the canonical-before-persist source order still holds "
        "(state_x/_r3_r3_a1_qualification_tests.py, _r3_r3_a1_r1_qualification_tests.py)",
        "tests/unit/runtime/human/test_afs_w7_05_late_approval_routes.py",
    ),
    (
        _H_7F1BB9865C,
        "intergrax/runtime/nexus/orchestration/long_running_bridge.py",
        "AFS-W7-05 closure 7f1bb9865c: an answer to a paused task is admitted and claimed canonically before "
        "the resume is announced; repeated, unusable or terminal answers are refused without ending the task "
        "(INV-27); the answer is admitted and claimed before the resume is announced, so the order of events "
        "changes and a refused answer publishes no resume or terminal event. Replay: no replay L2 test "
        "asserts the old announcement order; the canonical-before-persist source order still holds "
        "(state_x/_r3_r3_a1_qualification_tests.py, _r3_r3_a1_r1_qualification_tests.py)",
        "tests/unit/runtime/human/test_afs_w7_05_late_approval_routes.py",
    ),
    (
        _H_7F1BB9865C,
        "intergrax/runtime/nexus/nexus_loop.py",
        "AFS-W7-05 closure 7f1bb9865c: an answer to a paused task is admitted and claimed canonically before "
        "the resume is announced; repeated, unusable or terminal answers are refused without ending the task "
        "(INV-27); the answer is admitted and claimed before the resume is announced, so the order of events "
        "changes and a refused answer publishes no resume or terminal event. Replay: no replay L2 test "
        "asserts the old announcement order; the canonical-before-persist source order still holds "
        "(state_x/_r3_r3_a1_qualification_tests.py, _r3_r3_a1_r1_qualification_tests.py)",
        "tests/unit/runtime/human/test_afs_w7_05_late_approval_routes.py",
    ),
    (
        _H_FCF6743849,
        "intergrax/runtime/execution/host_task.py",
        "AFS-W7-05 closure fcf6743849: an answer to a paused task is admitted and claimed canonically before "
        "the resume is announced; repeated, unusable or terminal answers are refused without ending the task "
        "(INV-27); the answer is admitted and claimed before the resume is announced, so the order of events "
        "changes and a refused answer publishes no resume or terminal event. Replay: no replay L2 test "
        "asserts the old announcement order; the canonical-before-persist source order still holds "
        "(state_x/_r3_r3_a1_qualification_tests.py, _r3_r3_a1_r1_qualification_tests.py)",
        "tests/unit/runtime/human/test_afs_w7_05_late_approval_routes.py",
    ),
    (
        _H_EE936C2AA9,
        "intergrax/runtime/execution/orchestration.py",
        "AFS-W7-05 closure ee936c2aa9: an answer to a paused task is admitted and claimed canonically before "
        "the resume is announced; repeated, unusable or terminal answers are refused without ending the task "
        "(INV-27); the answer is admitted and claimed before the resume is announced, so the order of events "
        "changes and a refused answer publishes no resume or terminal event. Replay: no replay L2 test "
        "asserts the old announcement order; the canonical-before-persist source order still holds "
        "(state_x/_r3_r3_a1_qualification_tests.py, _r3_r3_a1_r1_qualification_tests.py)",
        "tests/unit/runtime/human/test_afs_w7_05_late_approval_routes.py",
    ),
    (
        _H_6750C54641,
        "intergrax/runtime/execution/debug_lab_nexus_loop.py",
        "AFS-W7-05 closure 6750c54641: the debug lab loop is built with a logging notification adapter",
        "tests/unit/runtime/human/test_afs_w7_05_late_approval_routes.py",
    ),
    (
        _H_18FF416DA5,
        "intergrax/runtime/human/pause.py",
        "AFS-W7-05 closure 18ff416da5: a human answer is validated and claimed once; an approval after the "
        "deadline is refused and an unusable answer is a typed refusal (INV-27); an approval of a timed "
        "request without a stored deadline is refused too, and a snapshot stored without approver never "
        "matches a repeated answer. Replay: no replay L2 test relies on the old acceptance (the one timed "
        "request sets a deadline, state_x/_r3_r4_qualification_tests.py) and no stored continuation snapshot "
        "is in the replay evidence",
        "tests/unit/runtime/human/test_afs_w7_05_late_approval.py",
    ),
    (
        _H_18FF416DA5,
        "intergrax/contracts/execution_continuation.py",
        "AFS-W7-05 closure 18ff416da5: the pending continuation gains an optional approver key (default None)"
        " under the same schema id pending_execution_continuation.v1, so the same approver can repeat a "
        "claimed answer; old snapshots load with approver empty and a repeated answer to them is refused; "
        'older code, with extra="forbid", refuses snapshots that carry the key. Replay: no stored '
        "continuation snapshot exists in the replay evidence; the compatibility inventory covers this family "
        "by path and schema id only",
        "tests/unit/runtime/human/test_afs_w7_05_claim_reentry.py",
    ),
    (
        _H_7F1BB9865C,
        "intergrax/runtime/events/runtime_event_metric_scope.py",
        "AFS-W7-05 closure 7f1bb9865c: the active metric scope refusal is a typed RuntimeError subclass",
        "tests/unit/runtime/events/test_transport_read.py",
    ),
    (
        _H_57A4B66A21,
        "intergrax/runtime/execution/worker_recovery_governed_fulfillment_composition.py",
        "AFS-W7-05 closure 57a4b66a21: the recovery fulfillment composition moved from autonomous_work to the "
        "execution runtime (relocation)",
        "tests/unit/autonomous_work/test_uca6c_r6_r5_8_r2_h1_r1_production_composition_contract.py",
    ),
    (
        _H_E3F3B16B2F,
        "intergrax/platform/enterprise_audit/impact_map.py",
        "AFS-W7-05 closure e3f3b16b2f: AFS-W7-05 P17: PDC-touched modules map to existing checks or get FULL "
        "impact; the JSON is the generator output; no check or id is added or removed",
        "tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py",
    ),
    (
        _H_E3F3B16B2F,
        "intergrax/platform/enterprise_audit/data/changed_since_impact_map.v1.json",
        "AFS-W7-05 closure e3f3b16b2f: AFS-W7-05 P17: PDC-touched modules map to existing checks or get FULL "
        "impact; the JSON is the generator output; no check or id is added or removed",
        "tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py",
    ),
    (
        _H_158F400850,
        AFS_W7_SETTLED_LAB_ROUTER_PATH,
        "AFS-W7-05 closure 158f400850 (with db0e0139f4): the generated lab serving router refuses host-owned "
        "execution and identity keys in caller metadata (refuse_untrusted_caller_metadata) before it builds the "
        "Task; before, it copied the metadata. The EC03 settlement row and its witness describe the template "
        "before this change. Replay: no test under tests/qualification renders this template",
        "tests/unit/applications/test_caller_metadata_ingress_refusal.py",
    ),
    (
        _H_5F88E81103,
        "intergrax/integrations/providers/relational_store/postgresql/adapter.py",
        "ECS-S5-42 c627dc172d, 64fba7a672 and 5f88e81103 (since the 5c10fa9d4 row): execute() rolls back a failed "
        "statement; cancel_backend() sends the driver cancel under the cancel lock with a bounded wait, and on a "
        "timeout discards the connection and raises TimeoutError. Replay: no test under tests/qualification "
        "drives this adapter; test_postgresql_bounded_fetch.py was run with the cited file",
        "tests/unit/integrations/providers/relational_store/test_postgresql_cancel_bound.py",
    ),
    (
        _H_7E32996249,
        "intergrax/runtime/sandbox/session.py",
        "AFS-W7-05-P25 7e32996249 (DF-081): SandboxSession names the tenant directory with tenant_directory_name,"
        " so tenant ids that differ only in letter case no longer share a directory on a case-folding filesystem."
        " Lower-case plain tenant ids keep their directory name; every other id is named by a digest behind '~', "
        "so a session already on disk for such an id is not reattached (fail closed). Replay: no replay L2 test "
        "or fixture asserts a sandbox directory name",
        "tests/unit/runtime/sandbox/test_afs_w7_05_sandbox_tenant_case_scope.py",
    ),
    (
        _H_7E32996249,
        "intergrax/runtime/sandbox/manager.py",
        "AFS-W7-05-P25 7e32996249 (DF-081): resolve_session looks a session up under the same "
        "tenant_directory_name, so a tenant differing only in letter case cannot reattach it. Lower-case plain "
        "tenant ids keep their directory name; every other id is named by a digest behind '~', so a session "
        "already on disk for such an id is not reattached (fail closed). Replay: no replay L2 test or fixture "
        "asserts a sandbox directory name",
        "tests/unit/runtime/sandbox/test_afs_w7_05_sandbox_tenant_case_scope.py",
    ),
)
