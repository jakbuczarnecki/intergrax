# © Artur Czarnecki. All rights reserved.

"""ROADMAP-REPLAY-X L2 + PRE-ENT L3 — scoped production delta dispositions."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from tests.qualification.roadmap_replay_x._afs_w2_08_guards_prod_delta import (
    AFS_W2_08_GUARDS_PROD_DELTA_BATCHES,
    AFS_W2_08_GUARDS_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._afs_w2_08_p16_prod_delta import (
    AFS_W2_08_P16_PROD_DELTA_BATCHES,
    AFS_W2_08_P16_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._afs_w2_08_p17_prod_delta import (
    AFS_W2_08_P17_PROD_DELTA_BATCHES,
    AFS_W2_08_P17_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._afs_w2_08_p19_prod_delta import (
    AFS_W2_08_P19_PROD_DELTA_BATCHES,
    AFS_W2_08_P19_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._afs_w2_08_p22_prod_delta import (
    AFS_W2_08_P22_PROD_DELTA_BATCHES,
    AFS_W2_08_P22_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._afs_w2_08_p25_prod_delta import (
    AFS_W2_08_P25_PROD_DELTA_BATCHES,
    AFS_W2_08_P25_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._afs_w2_08_p27_prod_delta import (
    AFS_W2_08_P27_PROD_DELTA_BATCHES,
    AFS_W2_08_P27_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._afs_w2_08_p32_prod_delta import (
    AFS_W2_08_P32_PROD_DELTA_BATCHES,
    AFS_W2_08_P32_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._afs_w2_08_p35_prod_delta import (
    AFS_W2_08_P35_PROD_DELTA_BATCHES,
    AFS_W2_08_P35_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._afs_w2_08_p46_prod_delta import (
    AFS_W2_08_P46_PROD_DELTA_ROWS,
    AFS_W2_08_P46_QUALIFICATION_HEADS,
)
from tests.qualification.roadmap_replay_x._afs_w2_08_p53_prod_delta import (
    AFS_W2_08_P53_PROD_DELTA_ROWS,
    AFS_W2_08_P53_QUALIFICATION_HEADS,
)
from tests.qualification.roadmap_replay_x._afs_w2_08_prod_delta import (
    AFS_W2_08_PROD_DELTA_BATCHES,
    AFS_W2_08_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._afs_w2_09_prod_delta import (
    AFS_W2_09_CONSUMER_PROD_DELTA_BATCHES,
    AFS_W2_09_CONSUMER_QUALIFICATION_HEAD,
    AFS_W2_09_HOOK_TENANT_PROD_DELTA_BATCHES,
    AFS_W2_09_HOOK_TENANT_QUALIFICATION_HEAD,
    AFS_W2_09_PROD_DELTA_BATCHES,
    AFS_W2_09_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._afs_w3_22_doctor_prod_delta import (
    AFS_W3_22_DOCTOR_PROD_DELTA_BATCHES,
    AFS_W3_22_DOCTOR_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._afs_w3_22_p27_prod_delta import (
    AFS_W3_22_P27_PROD_DELTA_ROWS,
    AFS_W3_22_P27_QUALIFICATION_HEADS,
)
from tests.qualification.roadmap_replay_x._afs_w3_22_prod_delta import (
    AFS_W3_22_PROD_DELTA_BATCHES,
    AFS_W3_22_QUALIFICATION_HEAD,
    AFS_W3_22_ROUTING_PROD_DELTA_BATCHES,
    AFS_W3_22_ROUTING_QUALIFICATION_HEAD,
    ECS_S5_39_MRP_PROD_DELTA_BATCHES,
    ECS_S5_39_MRP_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._afs_w7_05_closure_prod_delta import (
    AFS_W7_SETTLED_LAB_ROUTER_HEAD,
    AFS_W7_SETTLED_LAB_ROUTER_PATH,
)
from tests.qualification.roadmap_replay_x._afs_w7_05_p233_prod_delta import (
    AFS_W7_SETTLED_DEBT03_HEAD,
    AFS_W7_SETTLED_DEBT03_PATHS,
)
from tests.qualification.roadmap_replay_x._afs_w7_prod_delta import (
    AFS_W7_PROD_DELTA_ROWS,
    AFS_W7_QUALIFICATION_HEADS,
)
from tests.qualification.roadmap_replay_x._ec03_prod_delta import (
    EC03_LKW_POLICY_WIRING_PATH,
    EC03_LKW_REPLAY_QUALIFICATION_HEAD,
    EC03_REPLAY_QUALIFICATION_HEAD,
    EC03_RESIDUAL_SETTLEMENT_HEAD,
    EC03_SETTLED_RESIDUAL_PATHS,
    ec03_accepted_prod_delta_batches,
    ec03_residual_scoped_paths,
)
from tests.qualification.roadmap_replay_x._ecs_s1_16_r1_prod_delta import (
    ECS_S1_16_R1_PROD_DELTA_BATCHES,
    ECS_S1_16_R1_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp3_prod_delta import (
    ECS_S2_01_RP3_A07_PROD_DELTA_BATCHES,
    ECS_S2_01_RP3_A07_QUALIFICATION_HEAD,
    ECS_S2_01_RP3_PROD_DELTA_BATCHES,
    ECS_S2_01_RP3_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp4_prod_delta import (
    ECS_S2_01_RP4_PROD_DELTA_BATCHES,
    ECS_S2_01_RP4_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp5_prod_delta import (
    ECS_S2_01_RP5_PROD_DELTA_BATCHES,
    ECS_S2_01_RP5_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp6_prod_delta import (
    ECS_S2_01_RP6_PROD_DELTA_BATCHES,
    ECS_S2_01_RP6_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp7_prod_delta import (
    ECS_S2_01_RP7_PROD_DELTA_BATCHES,
    ECS_S2_01_RP7_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp10_prod_delta import (
    ECS_S2_01_RP10_PROD_DELTA_BATCHES,
    ECS_S2_01_RP10_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp11_prod_delta import (
    ECS_S2_01_RP11_PROD_DELTA_BATCHES,
    ECS_S2_01_RP11_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp12_prod_delta import (
    ECS_S2_01_RP12_PROD_DELTA_BATCHES,
    ECS_S2_01_RP12_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp13_prod_delta import (
    ECS_S2_01_RP13_PROD_DELTA_BATCHES,
    ECS_S2_01_RP13_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp14_prod_delta import (
    ECS_S2_01_RP14_PROD_DELTA_BATCHES,
    ECS_S2_01_RP14_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp15_prod_delta import (
    ECS_S2_01_RP15_PROD_DELTA_BATCHES,
    ECS_S2_01_RP15_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp16_prod_delta import (
    ECS_S2_01_RP16_PROD_DELTA_BATCHES,
    ECS_S2_01_RP16_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp17_prod_delta import (
    ECS_S2_01_RP17_PROD_DELTA_BATCHES,
    ECS_S2_01_RP17_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp18_prod_delta import (
    ECS_S2_01_RP18_PROD_DELTA_BATCHES,
    ECS_S2_01_RP18_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp19_prod_delta import (
    ECS_S2_01_RP19_PROD_DELTA_BATCHES,
    ECS_S2_01_RP19_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp20_prod_delta import (
    ECS_S2_01_RP20_PROD_DELTA_BATCHES,
    ECS_S2_01_RP20_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp21_prod_delta import (
    ECS_S2_01_RP21_PROD_DELTA_BATCHES,
    ECS_S2_01_RP21_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp22_prod_delta import (
    ECS_S2_01_RP22_PROD_DELTA_BATCHES,
    ECS_S2_01_RP22_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp23_prod_delta import (
    ECS_S2_01_RP23_PROD_DELTA_BATCHES,
    ECS_S2_01_RP23_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp24_merge_prod_delta import (
    ECS_S2_01_RP24_MERGE_PROD_DELTA_BATCHES,
    ECS_S2_01_RP24_MERGE_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp24_prod_delta import (
    ECS_S2_01_RP24_PROD_DELTA_BATCHES,
    ECS_S2_01_RP24_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_s5_13_res_prod_delta import (
    ECS_S5_13_RES_PROD_DELTA_BATCHES,
    ECS_S5_13_RES_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_x_prodv_r1_prod_delta import (
    ECS_X_PRODV_R1_PROD_DELTA_BATCHES,
    ECS_X_PRODV_R1_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_x_prodv_r2_prod_delta import (
    ECS_X_PRODV_R2_PROD_DELTA_BATCHES,
    ECS_X_PRODV_R2_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_x_prodv_r3_prod_delta import (
    ECS_X_PRODV_R3_PROD_DELTA_BATCHES,
    ECS_X_PRODV_R3_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._ecs_x_prodv_r4_prod_delta import (
    ECS_X_PRODV_R4_PROD_DELTA_BATCHES,
    ECS_X_PRODV_R4_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._pre_ent_l3_prod_delta import (
    PRE_ENT_L3_PROD_DELTA_BATCHES,
    PRE_ENT_REPLAY_L3_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._replay_constants import REPLAY_X_REPIN_BASE_SHA
from tests.qualification.roadmap_replay_x._scoped_regression_evidence import (
    REPLAY_X_SCOPED_REGRESSION_EVIDENCE,
    scoped_regression_evidence_violations,
)
from tests.qualification.roadmap_replay_x._w06_eqo_prod_delta import (
    W06_EQO_PROD_DELTA_BATCHES,
    W06_EQO_REPLAY_QUALIFICATION_HEAD,
)

REPLAY_X_L2_QUALIFICATION_HEAD: Final[str] = PRE_ENT_REPLAY_L3_QUALIFICATION_HEAD
_REPLAY_X_L2_CTRL_X_QUALIFICATION_HEAD: Final[str] = "91649e5d883664a855c02dea1baf14d467052fca"
# TOOL-LIFE-X (#1663): revision of `development` at which test_postgresql_bounded_fetch.py was run green
# (26 passed, `uv run --extra integrations-postgresql pytest <file>`, exit 0). Path-exact; not an independent replay.
_TOOL_LIFE_X_QUALIFICATION_HEAD: Final[str] = "9c16dd418843fd67dbedfb4460994870a55d3e5a"
_ALLOWED_QUALIFICATION_HEADS: Final[frozenset[str]] = frozenset(
    {
        REPLAY_X_L2_QUALIFICATION_HEAD,
        _REPLAY_X_L2_CTRL_X_QUALIFICATION_HEAD,
        W06_EQO_REPLAY_QUALIFICATION_HEAD,
        EC03_REPLAY_QUALIFICATION_HEAD,
        EC03_LKW_REPLAY_QUALIFICATION_HEAD,
        EC03_RESIDUAL_SETTLEMENT_HEAD,
        AFS_W2_08_QUALIFICATION_HEAD,
        AFS_W2_09_QUALIFICATION_HEAD,
        AFS_W2_09_HOOK_TENANT_QUALIFICATION_HEAD,
        AFS_W2_09_CONSUMER_QUALIFICATION_HEAD,
        _TOOL_LIFE_X_QUALIFICATION_HEAD,
        AFS_W2_08_P16_QUALIFICATION_HEAD,
        AFS_W2_08_P17_QUALIFICATION_HEAD,
        AFS_W2_08_P19_QUALIFICATION_HEAD,
        AFS_W2_08_P22_QUALIFICATION_HEAD,
        AFS_W2_08_P25_QUALIFICATION_HEAD,
        AFS_W3_22_QUALIFICATION_HEAD,
        AFS_W3_22_ROUTING_QUALIFICATION_HEAD,
        ECS_S5_39_MRP_QUALIFICATION_HEAD,
        AFS_W2_08_GUARDS_QUALIFICATION_HEAD,
        ECS_S5_13_RES_QUALIFICATION_HEAD,
        ECS_S2_01_RP3_QUALIFICATION_HEAD,
        ECS_S2_01_RP3_A07_QUALIFICATION_HEAD,
        ECS_S1_16_R1_QUALIFICATION_HEAD,
        AFS_W2_08_P27_QUALIFICATION_HEAD,
        AFS_W3_22_DOCTOR_QUALIFICATION_HEAD,
        ECS_X_PRODV_R1_QUALIFICATION_HEAD,
        ECS_X_PRODV_R2_QUALIFICATION_HEAD,
        ECS_X_PRODV_R3_QUALIFICATION_HEAD,
        AFS_W2_08_P32_QUALIFICATION_HEAD,
        AFS_W2_08_P35_QUALIFICATION_HEAD,
        ECS_S2_01_RP4_QUALIFICATION_HEAD,
        ECS_S2_01_RP5_QUALIFICATION_HEAD,
        ECS_S2_01_RP6_QUALIFICATION_HEAD,
        ECS_S2_01_RP7_QUALIFICATION_HEAD,
        ECS_S2_01_RP10_QUALIFICATION_HEAD,
        ECS_S2_01_RP11_QUALIFICATION_HEAD,
        ECS_S2_01_RP12_QUALIFICATION_HEAD,
        ECS_S2_01_RP13_QUALIFICATION_HEAD,
        ECS_S2_01_RP14_QUALIFICATION_HEAD,
        ECS_S2_01_RP15_QUALIFICATION_HEAD,
        ECS_S2_01_RP16_QUALIFICATION_HEAD,
        ECS_S2_01_RP17_QUALIFICATION_HEAD,
        ECS_S2_01_RP18_QUALIFICATION_HEAD,
        ECS_S2_01_RP19_QUALIFICATION_HEAD,
        ECS_S2_01_RP20_QUALIFICATION_HEAD,
        ECS_S2_01_RP21_QUALIFICATION_HEAD,
        ECS_S2_01_RP22_QUALIFICATION_HEAD,
        ECS_S2_01_RP23_QUALIFICATION_HEAD,
        ECS_S2_01_RP24_QUALIFICATION_HEAD,
        ECS_S2_01_RP24_MERGE_QUALIFICATION_HEAD,
        ECS_X_PRODV_R4_QUALIFICATION_HEAD,
        *AFS_W2_08_P46_QUALIFICATION_HEADS,
        *AFS_W2_08_P53_QUALIFICATION_HEADS,
        *AFS_W3_22_P27_QUALIFICATION_HEADS,
        *AFS_W7_QUALIFICATION_HEADS,
    }
)
_DUP_X_PIN = "a7d83925b375b5f08eb0f175ced2c17fa026bba9"
# ECS-S2-03: the unscoped-delta gate counts from the re-pin base (see _replay_constants.py); the scoped rows
# above keep being checked against the DUP-X acceptance pin.
_REPIN_BASE: Final[str] = REPLAY_X_REPIN_BASE_SHA


@dataclass(frozen=True, slots=True)
class ProdDeltaDisposition:
    path: str
    disposition: str
    regression_evidence: str
    qualification_head_sha: str = REPLAY_X_L2_QUALIFICATION_HEAD


_scoped = REPLAY_X_SCOPED_REGRESSION_EVIDENCE[0]

_CTRL_X_L2: Final[ProdDeltaDisposition] = ProdDeltaDisposition(
    path=_scoped.prod_path,
    disposition="CTRL-X pyright callback typing + ruff format; admission/shutdown semantics unchanged",
    regression_evidence=_scoped.regression_test_module,
    qualification_head_sha=_REPLAY_X_L2_CTRL_X_QUALIFICATION_HEAD,
)

_PRE_ENT_ROWS: list[ProdDeltaDisposition] = []
for batch in PRE_ENT_L3_PROD_DELTA_BATCHES:
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        if path == _scoped.prod_path:
            continue
        _PRE_ENT_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
            )
        )

_W06_ROWS: list[ProdDeltaDisposition] = []
for batch in W06_EQO_PROD_DELTA_BATCHES:
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        _W06_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
                qualification_head_sha=W06_EQO_REPLAY_QUALIFICATION_HEAD,
            )
        )

_EC03_ROWS: list[ProdDeltaDisposition] = []
for batch in ec03_accepted_prod_delta_batches():
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        if path == EC03_LKW_POLICY_WIRING_PATH:
            qual_head = EC03_LKW_REPLAY_QUALIFICATION_HEAD
        elif path in EC03_SETTLED_RESIDUAL_PATHS:
            qual_head = EC03_RESIDUAL_SETTLEMENT_HEAD
        else:
            qual_head = EC03_REPLAY_QUALIFICATION_HEAD
        _EC03_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
                qualification_head_sha=qual_head,
            )
        )

_AFS_W2_08_ROWS: list[ProdDeltaDisposition] = []
for batch in AFS_W2_08_PROD_DELTA_BATCHES:
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        _AFS_W2_08_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
                qualification_head_sha=AFS_W2_08_QUALIFICATION_HEAD,
            )
        )

_AFS_W2_08_P16_ROWS: list[ProdDeltaDisposition] = [
    ProdDeltaDisposition(
        path=path,
        disposition=disposition,
        regression_evidence=regression_evidence,
        qualification_head_sha=AFS_W2_08_P16_QUALIFICATION_HEAD,
    )
    for path, disposition, regression_evidence in AFS_W2_08_P16_PROD_DELTA_BATCHES
]

_AFS_W2_08_P17_ROWS: list[ProdDeltaDisposition] = [
    ProdDeltaDisposition(
        path=path,
        disposition=disposition,
        regression_evidence=regression_evidence,
        qualification_head_sha=AFS_W2_08_P17_QUALIFICATION_HEAD,
    )
    for path, disposition, regression_evidence in AFS_W2_08_P17_PROD_DELTA_BATCHES
]

_AFS_W2_08_P19_ROWS: list[ProdDeltaDisposition] = []
for batch in AFS_W2_08_P19_PROD_DELTA_BATCHES:
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        _AFS_W2_08_P19_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
                qualification_head_sha=AFS_W2_08_P19_QUALIFICATION_HEAD,
            )
        )
_AFS_W2_08_P22_ROWS: list[ProdDeltaDisposition] = []
for batch in AFS_W2_08_P22_PROD_DELTA_BATCHES:
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        _AFS_W2_08_P22_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
                qualification_head_sha=AFS_W2_08_P22_QUALIFICATION_HEAD,
            )
        )
_AFS_W2_08_P25_ROWS: list[ProdDeltaDisposition] = []
for batch in AFS_W2_08_P25_PROD_DELTA_BATCHES:
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        _AFS_W2_08_P25_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
                qualification_head_sha=AFS_W2_08_P25_QUALIFICATION_HEAD,
            )
        )
_ECS_S5_13_RES_ROWS: list[ProdDeltaDisposition] = [
    ProdDeltaDisposition(
        path=path,
        disposition=disposition,
        regression_evidence=regression_evidence,
        qualification_head_sha=ECS_S5_13_RES_QUALIFICATION_HEAD,
    )
    for path, disposition, regression_evidence in ECS_S5_13_RES_PROD_DELTA_BATCHES
]

_ECS_S2_01_RP3_ROWS: list[ProdDeltaDisposition] = [
    ProdDeltaDisposition(
        path=path,
        disposition=disposition,
        regression_evidence=regression_evidence,
        qualification_head_sha=ECS_S2_01_RP3_QUALIFICATION_HEAD,
    )
    for path, disposition, regression_evidence in ECS_S2_01_RP3_PROD_DELTA_BATCHES
]

_ECS_S2_01_RP3_A07_ROWS: list[ProdDeltaDisposition] = [
    ProdDeltaDisposition(
        path=path,
        disposition=disposition,
        regression_evidence=regression_evidence,
        qualification_head_sha=ECS_S2_01_RP3_A07_QUALIFICATION_HEAD,
    )
    for path, disposition, regression_evidence in ECS_S2_01_RP3_A07_PROD_DELTA_BATCHES
]

_ECS_S1_16_R1_ROWS: list[ProdDeltaDisposition] = [
    ProdDeltaDisposition(
        path=path,
        disposition=disposition,
        regression_evidence=regression_evidence,
        qualification_head_sha=ECS_S1_16_R1_QUALIFICATION_HEAD,
    )
    for path, disposition, regression_evidence in ECS_S1_16_R1_PROD_DELTA_BATCHES
]

_AFS_W2_09_ROWS: list[ProdDeltaDisposition] = []
for batch in AFS_W2_09_PROD_DELTA_BATCHES:
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        _AFS_W2_09_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
                qualification_head_sha=AFS_W2_09_QUALIFICATION_HEAD,
            )
        )

_AFS_W2_09_HOOK_TENANT_ROWS: list[ProdDeltaDisposition] = []
for batch in AFS_W2_09_HOOK_TENANT_PROD_DELTA_BATCHES:
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        _AFS_W2_09_HOOK_TENANT_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
                qualification_head_sha=AFS_W2_09_HOOK_TENANT_QUALIFICATION_HEAD,
            )
        )

_AFS_W2_09_CONSUMER_ROWS: list[ProdDeltaDisposition] = []
for batch in AFS_W2_09_CONSUMER_PROD_DELTA_BATCHES:
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        _AFS_W2_09_CONSUMER_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
                qualification_head_sha=AFS_W2_09_CONSUMER_QUALIFICATION_HEAD,
            )
        )
_TOOL_LIFE_X_ROWS: Final[tuple[ProdDeltaDisposition, ...]] = (
    ProdDeltaDisposition(
        path="intergrax/integrations/providers/relational_store/postgresql/adapter.py",
        disposition=(
            "TOOL-LIFE-X #1663: cancel_backend() flags an active bounded fetch so it ends with QueryCanceled even "
            "when the cancel lands between FETCH statements; no fetch active: nothing flagged; "
            "import and format changes only otherwise"
        ),
        regression_evidence="tests/unit/integrations/providers/relational_store/test_postgresql_bounded_fetch.py",
        qualification_head_sha=_TOOL_LIFE_X_QUALIFICATION_HEAD,
    ),
)

_AFS_W3_22_ROWS: list[ProdDeltaDisposition] = []
for batch in AFS_W3_22_PROD_DELTA_BATCHES:
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        _AFS_W3_22_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
                qualification_head_sha=AFS_W3_22_QUALIFICATION_HEAD,
            )
        )

for batch in AFS_W3_22_ROUTING_PROD_DELTA_BATCHES:
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        _AFS_W3_22_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
                qualification_head_sha=AFS_W3_22_ROUTING_QUALIFICATION_HEAD,
            )
        )

for batch in ECS_S5_39_MRP_PROD_DELTA_BATCHES:
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        _AFS_W3_22_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
                qualification_head_sha=ECS_S5_39_MRP_QUALIFICATION_HEAD,
            )
        )

_AFS_W2_08_GUARDS_ROWS: list[ProdDeltaDisposition] = []
for batch in AFS_W2_08_GUARDS_PROD_DELTA_BATCHES:
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        _AFS_W2_08_GUARDS_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
                qualification_head_sha=AFS_W2_08_GUARDS_QUALIFICATION_HEAD,
            )
        )


def _rows_from_batches(batches: tuple[tuple[str, ...], ...], head: str) -> list[ProdDeltaDisposition]:
    rows: list[ProdDeltaDisposition] = []
    for batch in batches:
        *batch_paths, disposition, regression_evidence = batch
        for path in batch_paths:
            rows.append(
                ProdDeltaDisposition(
                    path=path,
                    disposition=disposition,
                    regression_evidence=regression_evidence,
                    qualification_head_sha=head,
                )
            )
    return rows


_AFS_W2_08_P27_ROWS = _rows_from_batches(AFS_W2_08_P27_PROD_DELTA_BATCHES, AFS_W2_08_P27_QUALIFICATION_HEAD)
_AFS_W3_22_DOCTOR_ROWS = _rows_from_batches(AFS_W3_22_DOCTOR_PROD_DELTA_BATCHES, AFS_W3_22_DOCTOR_QUALIFICATION_HEAD)
_ECS_X_PRODV_R1_ROWS = _rows_from_batches(ECS_X_PRODV_R1_PROD_DELTA_BATCHES, ECS_X_PRODV_R1_QUALIFICATION_HEAD)
_ECS_X_PRODV_R2_ROWS = _rows_from_batches(ECS_X_PRODV_R2_PROD_DELTA_BATCHES, ECS_X_PRODV_R2_QUALIFICATION_HEAD)
_ECS_X_PRODV_R3_ROWS = _rows_from_batches(ECS_X_PRODV_R3_PROD_DELTA_BATCHES, ECS_X_PRODV_R3_QUALIFICATION_HEAD)
_AFS_W2_08_P32_ROWS = _rows_from_batches(AFS_W2_08_P32_PROD_DELTA_BATCHES, AFS_W2_08_P32_QUALIFICATION_HEAD)
_AFS_W2_08_P35_ROWS = _rows_from_batches(AFS_W2_08_P35_PROD_DELTA_BATCHES, AFS_W2_08_P35_QUALIFICATION_HEAD)
_ECS_S2_01_RP4_ROWS = [
    ProdDeltaDisposition(
        path=path,
        disposition=disposition,
        regression_evidence=regression_evidence,
        qualification_head_sha=ECS_S2_01_RP4_QUALIFICATION_HEAD,
    )
    for path, disposition, regression_evidence in ECS_S2_01_RP4_PROD_DELTA_BATCHES
]
_ECS_S2_01_RP5_ROWS = [
    ProdDeltaDisposition(
        path=path,
        disposition=disposition,
        regression_evidence=regression_evidence,
        qualification_head_sha=ECS_S2_01_RP5_QUALIFICATION_HEAD,
    )
    for path, disposition, regression_evidence in ECS_S2_01_RP5_PROD_DELTA_BATCHES
]
_ECS_S2_01_RP6_ROWS = [
    ProdDeltaDisposition(
        path=path,
        disposition=disposition,
        regression_evidence=regression_evidence,
        qualification_head_sha=ECS_S2_01_RP6_QUALIFICATION_HEAD,
    )
    for path, disposition, regression_evidence in ECS_S2_01_RP6_PROD_DELTA_BATCHES
]
_ECS_S2_01_RP7_ROWS = [
    ProdDeltaDisposition(
        path=path,
        disposition=disposition,
        regression_evidence=regression_evidence,
        qualification_head_sha=ECS_S2_01_RP7_QUALIFICATION_HEAD,
    )
    for path, disposition, regression_evidence in ECS_S2_01_RP7_PROD_DELTA_BATCHES
]
_ECS_S2_01_RP10_ROWS = [
    ProdDeltaDisposition(
        path=path,
        disposition=disposition,
        regression_evidence=regression_evidence,
        qualification_head_sha=ECS_S2_01_RP10_QUALIFICATION_HEAD,
    )
    for path, disposition, regression_evidence in ECS_S2_01_RP10_PROD_DELTA_BATCHES
]
_ECS_S2_01_RP11_ROWS = _rows_from_batches(ECS_S2_01_RP11_PROD_DELTA_BATCHES, ECS_S2_01_RP11_QUALIFICATION_HEAD)
_ECS_S2_01_RP12_ROWS = _rows_from_batches(ECS_S2_01_RP12_PROD_DELTA_BATCHES, ECS_S2_01_RP12_QUALIFICATION_HEAD)
_ECS_S2_01_RP13_ROWS = _rows_from_batches(ECS_S2_01_RP13_PROD_DELTA_BATCHES, ECS_S2_01_RP13_QUALIFICATION_HEAD)
_ECS_S2_01_RP14_ROWS = _rows_from_batches(ECS_S2_01_RP14_PROD_DELTA_BATCHES, ECS_S2_01_RP14_QUALIFICATION_HEAD)
_ECS_S2_01_RP15_ROWS = _rows_from_batches(ECS_S2_01_RP15_PROD_DELTA_BATCHES, ECS_S2_01_RP15_QUALIFICATION_HEAD)
_ECS_S2_01_RP16_ROWS = _rows_from_batches(ECS_S2_01_RP16_PROD_DELTA_BATCHES, ECS_S2_01_RP16_QUALIFICATION_HEAD)
_ECS_S2_01_RP17_ROWS = _rows_from_batches(ECS_S2_01_RP17_PROD_DELTA_BATCHES, ECS_S2_01_RP17_QUALIFICATION_HEAD)
_ECS_S2_01_RP18_ROWS = _rows_from_batches(ECS_S2_01_RP18_PROD_DELTA_BATCHES, ECS_S2_01_RP18_QUALIFICATION_HEAD)
_ECS_S2_01_RP19_ROWS = _rows_from_batches(ECS_S2_01_RP19_PROD_DELTA_BATCHES, ECS_S2_01_RP19_QUALIFICATION_HEAD)
_ECS_S2_01_RP20_ROWS = _rows_from_batches(ECS_S2_01_RP20_PROD_DELTA_BATCHES, ECS_S2_01_RP20_QUALIFICATION_HEAD)
_ECS_S2_01_RP21_ROWS = _rows_from_batches(ECS_S2_01_RP21_PROD_DELTA_BATCHES, ECS_S2_01_RP21_QUALIFICATION_HEAD)
_ECS_S2_01_RP22_ROWS = _rows_from_batches(ECS_S2_01_RP22_PROD_DELTA_BATCHES, ECS_S2_01_RP22_QUALIFICATION_HEAD)
_ECS_S2_01_RP23_ROWS = _rows_from_batches(ECS_S2_01_RP23_PROD_DELTA_BATCHES, ECS_S2_01_RP23_QUALIFICATION_HEAD)
_ECS_S2_01_RP24_ROWS = _rows_from_batches(ECS_S2_01_RP24_PROD_DELTA_BATCHES, ECS_S2_01_RP24_QUALIFICATION_HEAD)
_ECS_S2_01_RP24_MERGE_ROWS = _rows_from_batches(
    ECS_S2_01_RP24_MERGE_PROD_DELTA_BATCHES, ECS_S2_01_RP24_MERGE_QUALIFICATION_HEAD
)
_ECS_X_PRODV_R4_ROWS = _rows_from_batches(ECS_X_PRODV_R4_PROD_DELTA_BATCHES, ECS_X_PRODV_R4_QUALIFICATION_HEAD)
_AFS_W2_08_P46_ROWS: list[ProdDeltaDisposition] = [
    ProdDeltaDisposition(
        path=path,
        disposition=disposition,
        regression_evidence=regression_evidence,
        qualification_head_sha=head,
    )
    for head, path, disposition, regression_evidence in AFS_W2_08_P46_PROD_DELTA_ROWS
]
_AFS_W2_08_P53_ROWS: list[ProdDeltaDisposition] = [
    ProdDeltaDisposition(
        path=path,
        disposition=disposition,
        regression_evidence=regression_evidence,
        qualification_head_sha=head,
    )
    for head, path, disposition, regression_evidence in AFS_W2_08_P53_PROD_DELTA_ROWS
]
_AFS_W3_22_P27_ROWS: list[ProdDeltaDisposition] = [
    ProdDeltaDisposition(
        path=path,
        disposition=disposition,
        regression_evidence=regression_evidence,
        qualification_head_sha=head,
    )
    for head, path, disposition, regression_evidence in AFS_W3_22_P27_PROD_DELTA_ROWS
]
_AFS_W7_ROWS: list[ProdDeltaDisposition] = [
    ProdDeltaDisposition(
        path=path,
        disposition=disposition,
        regression_evidence=regression_evidence,
        qualification_head_sha=head,
    )
    for head, path, disposition, regression_evidence in AFS_W7_PROD_DELTA_ROWS
]

REPLAY_X_L2_SCOPED_PROD_DELTA: Final[tuple[ProdDeltaDisposition, ...]] = (
    _CTRL_X_L2,
    *_PRE_ENT_ROWS,
    *_W06_ROWS,
    *_EC03_ROWS,
    *_AFS_W2_08_ROWS,
    *_AFS_W2_08_P16_ROWS,
    *_AFS_W2_08_P17_ROWS,
    *_AFS_W2_08_P19_ROWS,
    *_AFS_W2_08_P22_ROWS,
    *_AFS_W2_08_P25_ROWS,
    *_AFS_W2_09_ROWS,
    *_AFS_W2_09_HOOK_TENANT_ROWS,
    *_AFS_W2_09_CONSUMER_ROWS,
    *_TOOL_LIFE_X_ROWS,
    *_AFS_W3_22_ROWS,
    *_AFS_W2_08_GUARDS_ROWS,
    *_ECS_S5_13_RES_ROWS,
    *_ECS_S2_01_RP3_ROWS,
    *_ECS_S2_01_RP3_A07_ROWS,
    *_ECS_S1_16_R1_ROWS,
    *_AFS_W2_08_P27_ROWS,
    *_AFS_W3_22_DOCTOR_ROWS,
    *_ECS_X_PRODV_R1_ROWS,
    *_ECS_X_PRODV_R2_ROWS,
    *_ECS_X_PRODV_R3_ROWS,
    *_AFS_W2_08_P32_ROWS,
    *_AFS_W2_08_P35_ROWS,
    *_ECS_S2_01_RP4_ROWS,
    *_ECS_S2_01_RP5_ROWS,
    *_ECS_S2_01_RP6_ROWS,
    *_ECS_S2_01_RP7_ROWS,
    *_ECS_S2_01_RP10_ROWS,
    *_ECS_S2_01_RP11_ROWS,
    *_ECS_S2_01_RP12_ROWS,
    *_ECS_S2_01_RP13_ROWS,
    *_ECS_S2_01_RP14_ROWS,
    *_ECS_S2_01_RP15_ROWS,
    *_ECS_S2_01_RP16_ROWS,
    *_ECS_S2_01_RP17_ROWS,
    *_ECS_S2_01_RP18_ROWS,
    *_ECS_S2_01_RP19_ROWS,
    *_ECS_S2_01_RP20_ROWS,
    *_ECS_S2_01_RP21_ROWS,
    *_ECS_S2_01_RP22_ROWS,
    *_ECS_S2_01_RP23_ROWS,
    *_ECS_S2_01_RP24_ROWS,
    *_ECS_S2_01_RP24_MERGE_ROWS,
    *_ECS_X_PRODV_R4_ROWS,
    *_AFS_W2_08_P46_ROWS,
    *_AFS_W2_08_P53_ROWS,
    *_AFS_W3_22_P27_ROWS,
    *_AFS_W7_ROWS,
)

REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS: Final[frozenset[str]] = frozenset(
    row.path for row in REPLAY_X_L2_SCOPED_PROD_DELTA
)


def _prod_diff_paths(repo: Path, *roots: str, base: str | None = None) -> frozenset[str]:
    names = subprocess.check_output(
        ["git", "diff", "--name-only", f"{base or _DUP_X_PIN}..HEAD", "--", *roots],
        cwd=repo,
        text=True,
    ).splitlines()
    return frozenset(n.strip().replace("\\", "/") for n in names if n.strip())


def _path_in_tree(repo: Path, rev: str, path: str) -> bool:
    listed = subprocess.check_output(
        ["git", "ls-tree", "--name-only", rev, "--", path],
        cwd=repo,
        text=True,
    )
    return bool(listed.strip())


def _is_net_zero_absent(repo: Path, path: str) -> bool:
    """True only for a path that exists neither at HEAD nor at the DUP-X pin (add + delete, net zero)."""
    return not _path_in_tree(repo, "HEAD", path) and not _path_in_tree(repo, _DUP_X_PIN, path)


# ECS-S2-01-RP6: the only path whose EC03-era row is kept and which carries one additive row at the RP6 head.
ECS_S2_01_RP6_ADDITIVE_LKW_PATHS: Final[frozenset[str]] = frozenset({EC03_LKW_POLICY_WIRING_PATH})


def scoped_prod_delta_disposition_violations(repo: Path) -> tuple[str, ...]:
    violations: list[str] = list(scoped_regression_evidence_violations(repo))
    prod_diff = _prod_diff_paths(repo, "intergrax", "agents", "applications")
    residual = ec03_residual_scoped_paths()
    for row in REPLAY_X_L2_SCOPED_PROD_DELTA:
        if row.path in residual:
            violations.append(f"unauthorized_residual_scoped:{row.path}")
        if row.path in prod_diff:
            if row.path == EC03_LKW_POLICY_WIRING_PATH:
                # The EC03-era row keeps the LKW head; a later change of the path may carry exactly one more row at
                # the RP6 head (ECS-S2-01-RP6, explicit pinned path list). Any other head is wrong.
                allowed = {EC03_LKW_REPLAY_QUALIFICATION_HEAD}
                if row.path in ECS_S2_01_RP6_ADDITIVE_LKW_PATHS:
                    allowed.add(ECS_S2_01_RP6_QUALIFICATION_HEAD)
                if row.qualification_head_sha not in allowed:
                    violations.append(f"wrong_qualification_head:{row.path}")
            elif row.path in EC03_SETTLED_RESIDUAL_PATHS:
                # The settlement row keeps its head; a later change of the path may carry one more row at the RP5 head
                # (ECS-S2-01-RP5), which the freshness gate requires. AFS-W7-05 adds one path-exact head for the
                # generated lab router, which changed again after it, and one for exactly the two paths DEBT03
                # changed again. Any other head is wrong.
                allowed = {EC03_RESIDUAL_SETTLEMENT_HEAD, ECS_S2_01_RP5_QUALIFICATION_HEAD}
                if row.path == AFS_W7_SETTLED_LAB_ROUTER_PATH:
                    allowed.add(AFS_W7_SETTLED_LAB_ROUTER_HEAD)
                if row.path in AFS_W7_SETTLED_DEBT03_PATHS:
                    allowed.add(AFS_W7_SETTLED_DEBT03_HEAD)
                if row.qualification_head_sha not in allowed:
                    violations.append(f"wrong_qualification_head:{row.path}")
            elif row.qualification_head_sha in {EC03_LKW_REPLAY_QUALIFICATION_HEAD, EC03_RESIDUAL_SETTLEMENT_HEAD}:
                violations.append(f"wrong_qualification_head:{row.path}")
            elif row.qualification_head_sha not in _ALLOWED_QUALIFICATION_HEADS:
                violations.append(f"wrong_qualification_head:{row.path}")
            if not row.disposition.strip():
                violations.append(f"missing_disposition:{row.path}")
        elif row.path in REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS and not _is_net_zero_absent(repo, row.path):
            violations.append(f"scoped_path_not_in_prod_diff:{row.path}")
    return tuple(violations)


def historical_evidence_invalidation_violations(repo: Path) -> tuple[str, ...]:
    violations = list(scoped_prod_delta_disposition_violations(repo))
    for root in ("intergrax", "agents", "applications"):
        tier_diff = _prod_diff_paths(repo, root, base=_REPIN_BASE)
        unscoped = [p for p in tier_diff if p not in REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS]
        if unscoped:
            violations.append(f"unscoped_prod_delta:{root}:{unscoped[0]}")
    return tuple(violations)
