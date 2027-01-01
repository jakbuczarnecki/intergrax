# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.contracts import ToolContract, ToolRiskLevel, typed_result_invariant
from intergrax.tools.providers.invocation_requirements import REQUIRE_SHADOW_WORKSPACE
from intergrax.tools.providers.workspace.contracts import (
    WorkspaceArtifactOutput,
    WorkspaceDeleteFileInput,
    WorkspaceDeleteFileOutput,
    WorkspaceExportArtifactInput,
    WorkspaceExportArtifactOutput,
    WorkspaceImportArtifactInput,
    WorkspaceImportArtifactOutput,
    WorkspaceListFilesInput,
    WorkspaceListFilesOutput,
    WorkspaceReadFileInput,
    WorkspaceReadFileOutput,
    WorkspaceSearchInput,
    WorkspaceSearchOutput,
    WorkspaceSnapshotInput,
    WorkspaceSnapshotOutput,
    WorkspaceWriteFileInput,
)
from intergrax.tools.providers.workspace.handlers import (
    WorkspaceDeleteFileHandler,
    WorkspaceExportArtifactHandler,
    WorkspaceImportArtifactHandler,
    WorkspaceListFilesHandler,
    WorkspaceReadFileHandler,
    WorkspaceSearchHandler,
    WorkspaceSnapshotHandler,
    WorkspaceWriteFileHandler,
)
from intergrax.tools.providers.workspace.service import (
    WORKSPACE_DELETE_FILE_TOOL_ID,
    WORKSPACE_EXPORT_ARTIFACT_TOOL_ID,
    WORKSPACE_IMPORT_ARTIFACT_TOOL_ID,
    WORKSPACE_LIST_FILES_TOOL_ID,
    WORKSPACE_READ_FILE_TOOL_ID,
    WORKSPACE_SEARCH_TOOL_ID,
    WORKSPACE_SNAPSHOT_TOOL_ID,
    WORKSPACE_WRITE_FILE_TOOL_ID,
)
from intergrax.tools.registry.runtime import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext

WORKSPACE_BUNDLE_ID = "workspace"
WORKSPACE_TOOL_IDS: tuple[str, ...] = (
    WORKSPACE_WRITE_FILE_TOOL_ID,
    WORKSPACE_READ_FILE_TOOL_ID,
    WORKSPACE_LIST_FILES_TOOL_ID,
    WORKSPACE_SNAPSHOT_TOOL_ID,
    WORKSPACE_DELETE_FILE_TOOL_ID,
    WORKSPACE_SEARCH_TOOL_ID,
    WORKSPACE_EXPORT_ARTIFACT_TOOL_ID,
    WORKSPACE_IMPORT_ARTIFACT_TOOL_ID,
)


def _search_count_within_limit(args: WorkspaceSearchInput, out: WorkspaceSearchOutput) -> str | None:
    if out.match_count != len(out.matches):
        return "match_count_mismatch"
    return "match_limit_exceeded" if out.match_count > args.max_matches else None


def register_workspace_tools(registry: ToolRegistry, ctx: ToolWiringContext) -> None:
    registry.register(
        ToolContract(
            tool_id=WORKSPACE_WRITE_FILE_TOOL_ID,
            name=WORKSPACE_WRITE_FILE_TOOL_ID,
            description="Write a UTF-8 text file into the isolated shadow workspace for this task.",
            description_short="Write shadow workspace file.",
            input_schema=WorkspaceWriteFileInput,
            output_schema=WorkspaceArtifactOutput,
            error_mapping={},
            side_effects=True,
            category="workspace",
            risk_level=ToolRiskLevel.MEDIUM,
            tags=("workspace", "shadow", "filesystem"),
            invocation_wiring_requirements=REQUIRE_SHADOW_WORKSPACE,
        ),
        WorkspaceWriteFileHandler(ctx),
    )
    registry.register(
        ToolContract(
            tool_id=WORKSPACE_READ_FILE_TOOL_ID,
            name=WORKSPACE_READ_FILE_TOOL_ID,
            description="Read a UTF-8 text file from the shadow workspace.",
            description_short="Read shadow workspace file.",
            input_schema=WorkspaceReadFileInput,
            output_schema=WorkspaceReadFileOutput,
            error_mapping={},
            side_effects=False,
            category="workspace",
            risk_level=ToolRiskLevel.LOW,
            tags=("workspace", "shadow", "filesystem"),
            invocation_wiring_requirements=REQUIRE_SHADOW_WORKSPACE,
        ),
        WorkspaceReadFileHandler(ctx),
    )
    registry.register(
        ToolContract(
            tool_id=WORKSPACE_LIST_FILES_TOOL_ID,
            name=WORKSPACE_LIST_FILES_TOOL_ID,
            description="List artifact files currently stored in the shadow workspace.",
            description_short="List shadow workspace files.",
            input_schema=WorkspaceListFilesInput,
            output_schema=WorkspaceListFilesOutput,
            error_mapping={},
            side_effects=False,
            category="workspace",
            risk_level=ToolRiskLevel.LOW,
            tags=("workspace", "shadow", "filesystem"),
            invocation_wiring_requirements=REQUIRE_SHADOW_WORKSPACE,
        ),
        WorkspaceListFilesHandler(ctx),
    )
    registry.register(
        ToolContract(
            tool_id=WORKSPACE_SNAPSHOT_TOOL_ID,
            name=WORKSPACE_SNAPSHOT_TOOL_ID,
            description="Capture a point-in-time snapshot of all shadow workspace files.",
            description_short="Snapshot shadow workspace.",
            input_schema=WorkspaceSnapshotInput,
            output_schema=WorkspaceSnapshotOutput,
            error_mapping={},
            side_effects=False,
            category="workspace",
            risk_level=ToolRiskLevel.LOW,
            tags=("workspace", "shadow", "snapshot"),
            invocation_wiring_requirements=REQUIRE_SHADOW_WORKSPACE,
        ),
        WorkspaceSnapshotHandler(ctx),
    )
    registry.register(
        ToolContract(
            tool_id=WORKSPACE_DELETE_FILE_TOOL_ID,
            name=WORKSPACE_DELETE_FILE_TOOL_ID,
            description="Delete a file from the shadow workspace.",
            description_short="Delete shadow workspace file.",
            input_schema=WorkspaceDeleteFileInput,
            output_schema=WorkspaceDeleteFileOutput,
            error_mapping={},
            side_effects=True,
            category="workspace",
            risk_level=ToolRiskLevel.MEDIUM,
            tags=("workspace", "shadow", "filesystem"),
            invocation_wiring_requirements=REQUIRE_SHADOW_WORKSPACE,
        ),
        WorkspaceDeleteFileHandler(ctx),
    )
    registry.register(
        ToolContract(
            tool_id=WORKSPACE_SEARCH_TOOL_ID,
            name=WORKSPACE_SEARCH_TOOL_ID,
            description="Search for a text substring across UTF-8 files in the shadow workspace.",
            description_short="Search shadow workspace files.",
            input_schema=WorkspaceSearchInput,
            output_schema=WorkspaceSearchOutput,
            result_invariants=(
                typed_result_invariant(WorkspaceSearchInput, WorkspaceSearchOutput, _search_count_within_limit),
            ),
            error_mapping={},
            side_effects=False,
            category="workspace",
            risk_level=ToolRiskLevel.LOW,
            tags=("workspace", "shadow", "search"),
        ),
        WorkspaceSearchHandler(ctx),
    )
    registry.register(
        ToolContract(
            tool_id=WORKSPACE_EXPORT_ARTIFACT_TOOL_ID,
            name=WORKSPACE_EXPORT_ARTIFACT_TOOL_ID,
            description="Export a shadow workspace artifact to configured object storage.",
            description_short="Export workspace artifact.",
            input_schema=WorkspaceExportArtifactInput,
            output_schema=WorkspaceExportArtifactOutput,
            error_mapping={},
            side_effects=True,
            category="workspace",
            risk_level=ToolRiskLevel.MEDIUM,
            tags=("workspace", "shadow", "storage", "export"),
        ),
        WorkspaceExportArtifactHandler(ctx),
    )
    registry.register(
        ToolContract(
            tool_id=WORKSPACE_IMPORT_ARTIFACT_TOOL_ID,
            name=WORKSPACE_IMPORT_ARTIFACT_TOOL_ID,
            description="Import an object storage blob into the shadow workspace.",
            description_short="Import workspace artifact.",
            input_schema=WorkspaceImportArtifactInput,
            output_schema=WorkspaceImportArtifactOutput,
            error_mapping={},
            side_effects=True,
            category="workspace",
            risk_level=ToolRiskLevel.MEDIUM,
            tags=("workspace", "shadow", "storage", "import"),
        ),
        WorkspaceImportArtifactHandler(ctx),
    )
