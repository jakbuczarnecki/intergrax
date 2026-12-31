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

## Image size

Each of the eight application images now installs docling and what it depends on, including torch (the CPU wheels already in the lock), transformers and the OCR stack. Images that carried no local ML stack before grow considerably. Not measured.

## Tests

- Red (map changed, applications not yet declared), `-k shipped_providers`: 8 failed, 1 passed.
- Green: `test_application_dependency_model.py`, `test_dependency_governance.py`, `test_dep3_dependency_optionalization.py`, `test_dep1_dependency_foundation.py`: 42 passed.
- `uv lock --check` passes. `uv export --frozen --no-dev` for the lab and research projects lists `docling==2.76.0`.

## Limits

- No image was built and no package was installed; a real docling parse was not run.
- `rapidocr`, a docling dependency, requires the non-headless `opencv-python`. Whether the slim runtime images have the system libraries it needs for local parsing was not checked.
- The pip line in `infra/docker/docling/Dockerfile` (the separate parser server) was not changed.
