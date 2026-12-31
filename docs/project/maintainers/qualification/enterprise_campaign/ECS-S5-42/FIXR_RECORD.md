# ECS-S5-42 FIXR: runtime extras for the docling and requests based providers

Register row: FIXF-NO-EXTRA. Branch `ecs-s5-42-fixr`, base `4bf0123b5f` (ec-integration). No qualification claim.

## What was wrong

Shipped application profiles bind providers whose client package no runtime extra of the root project carried, so an application could not declare it:

- `docling` (document parser): only the `dev` extra carried it.
- `requests` (imported at module level by the Jina rerank provider and the Bing, Google CSE, Google Places and Reddit search providers): no extra named it.

## What changed

- Root `pyproject.toml`: new extra `parsing-docling` (`docling==2.76.0`) and new extra `integrations-requests` (`requests>=2.31,<3`; locked 2.34.2).
- `docling` is declared without `[all]`: the locked 2.76.0 has no extra of that name (`uv lock` warns so for the unchanged `dev` entry), and the imports of `opens.py` and of the docling chunking strategy (`docling_core`) come with the base package and its dependencies. Server mode uses only the core `httpx`.
- `uv.lock`: extras and application metadata only; 410 packages before and after, no name, version or source line changed.
- `tests/unit/applications/test_application_dependency_model.py`: the `None` entries for `docling`, `google_cse` and `jina_rerank` now name the extras.

## Applications

| Application | Declared |
| --- | --- |
| attestation_demo, dispute_sim, intergrax_assistant, lab, legal, local_workspace, poc_template | `parsing-docling` |
| research | `parsing-docling`, `integrations-requests` |
| governed_contractor | nothing (binds neither) |

Profiles are unchanged. In several applications the `docling` binding comes from an `IntegrationProfile` preset default, and the document parser is consumed by the RAG ingest path (`rag.ingest_document`). Whether each application ever runs that path was not determined; an application that never does carries the package only because of the binding.

## System libraries for local parsing

Importing what `opens.py` imports for local parsing loads `cv2` (checked by the campaign orchestrator on docling 2.76.0). The lock carries the non-headless `opencv-python`, which needs system libGL and glib; the application images installed only `libsqlite3-0`.

- `libgl1` and `libglib2.0-0` are added to the runtime stage of the eight `docker/Dockerfile` files of the applications that declare `parsing-docling`. governed_contractor is unchanged.
- `local_workspace_application/docker/Dockerfile.linux-certification` runs `uv sync --project applications/local_workspace_application`, so it installs the application's dependencies and gets the same two packages.
- Scaffold: every generated profile (lab, product) binds the document parser, so `platform_extras_for_profile` now returns `parsing-docling` and `render_runtime_graph_dockerfile` installs both packages. That template also writes the Dockerfile of a materialized build context, including for governed_contractor; `build_application_image.py` then replaces it with the committed application Dockerfile.
- The package names are those of Debian bookworm, the base of these images.

## Image size

Each of the eight application images now installs docling and what it depends on, including torch (the CPU wheels already in the lock), transformers and the OCR stack. Images that carried no local ML stack before grow considerably. Not measured.

## Tests

- Red (map changed, applications not yet declared), `-k shipped_providers`: 8 failed, 1 passed.
- Green (first commit): `test_application_dependency_model.py`, `test_dependency_governance.py`, `test_dep3_dependency_optionalization.py`, `test_dep1_dependency_foundation.py`: 42 passed.
- Red for the system packages (`-k system_packages`): 10 failed, 1 skipped.
- Green (system packages): `test_application_dependency_model.py`, `test_application_deploy_triad.py`, `test_application_startup_guards.py`, `test_poc_template_application.py`, `test_scaffold_application.py`, `test_scaffold_product_application.py`, `tests/unit/scaffold/test_scaffold_deploy_triad.py`: 54 passed, 1 skipped (governed_contractor).
- `uv lock --check` passes. `uv export --frozen --no-dev` for the lab and research projects lists `docling==2.76.0`.

## Limits

- No image was built or pulled and no package was installed; a real docling parse was not run, so whether these two system packages are sufficient is not verified.
- Seen, not verified and not changed: the Linux certification Dockerfile keeps three agents in the workspace members, while the local_workspace project depends on six.
- The pip line in `infra/docker/docling/Dockerfile` (the separate parser server) was not changed.
