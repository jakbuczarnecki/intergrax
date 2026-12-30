# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP19 production delta disposition: the compose edit of ECS-S5-42-FIXK.

One path-exact row, head = f9c5ff33cf. The description was written from the diff. The witness is the test file that
reads the compose file and asserts the edited values; its runs are recorded under ``ECS-S5-42``, and a row is not a
``witness=PASS`` claim. Produced by the implementer; not an independent verification.
"""

from __future__ import annotations

from typing import Final

# The product commit of ECS-S5-42-FIXK.
ECS_S2_01_RP19_QUALIFICATION_HEAD: Final[str] = "f9c5ff33cf61a20f8095060cdb5e6def1c85281e"

ECS_S2_01_RP19_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "applications/local_workspace_application/docker/file-watcher-e2e.compose.yml",
        (
            "f9c5ff33cf: the file watcher proof stack sets the host tenant of local_workspace and "
            "lkw-background-worker to the watcher tenant."
        ),
        "tests/unit/applications/local_workspace_application/test_lkw_file_watcher_e2e_proof.py",
    ),
)
