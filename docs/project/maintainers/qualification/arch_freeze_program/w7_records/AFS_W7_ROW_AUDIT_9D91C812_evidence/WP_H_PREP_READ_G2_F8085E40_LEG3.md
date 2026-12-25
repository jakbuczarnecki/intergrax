# Preparation read at G2 f8085e40, third leg (not a verdict)

Package WP-H. Item AFS-W7-05-P153. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
Tree read: `f8085e40f474460bf00fa8cc0357d539f4cecd53`. Earlier files are unchanged. This file is not a verdict and changes no row status; it counts for nothing until a verdict is stated at a pinned M3. The rules of the second leg are applied unchanged. Paths are under `intergrax/` unless they start with another root.

## Part A: the limits stated in the second leg

### Further facts that would each fail a row

| No | Rows | Fact, file and line | Cause key | Smallest closing action | Held path |
| --- | --- | --- | --- | --- | --- |
| A6 | CTR-02, CTR-06 (LOW) | `integrations/contracts/observability_backend.py` lines 61-74: the neutral metrics port, which names Prometheus, Elasticsearch and OTel as implementations, takes `promql` and declares it "a PromQL query" of the Prometheus API. The Elasticsearch implementation reads the same argument as a Lucene query (`integrations/providers/observability_backend/elasticsearch/client.py` line 210), and the Braintrust one ignores it | K3 | rename to a provider-native `query` and say so in the contract, in the port and every implementation | yes |
| A5 (extension) | CTR-02, CTR-06 (LOW) | the same cause as A5 has a second site: `runtime/capacity/provisioner.py` lines 23-37, public ports `KubernetesCapacityReader`, `CeleryCapacityReader`, `KubernetesScaler`, `CeleryScaler`, taken as two named backend slots by `ScalingProvisioner` (lines 73-74); `runtime/capacity/control_plane_governance.py` lines 28-30, 98-123 carries the Celery pool resource and revision tokens | K3 | close A5 over these as well: neutral worker-pool and deployment ports and tokens | yes |

The A5 repair unit in work has to cover the second site, or A5 stays true after it.

### Seen and not counted, with the reason

| Item | Why it does not fail | Risk |
| --- | --- | --- |
| `IssueTracker.search_issues(jql: str)`, `integrations/contracts/issue_tracker.py` line 49 | The contract declares the value as the provider-native query language ("JQL for Jira"), so no behaviour is bound to Jira; only the parameter name is vendor-specific | A stricter reader could count it. The same rename as A6 removes the question |
| `graph_store.py` line 34, "Cypher or vendor-neutral graph query" | A neutral path is declared | low |
| `ModelArtifactFormat` values `sklearn`, `ultralytics` | Artifact formats beside `onnx` and `remote` | low |
| `LLMProfile.lab()` Ollama default | Outside the freeze claim (OD-AF-26 R3, DF-055), as before | none new |
| `EscalationChannel` `slack`, `pagerduty`; `_docling_document` metadata key | Selectable identities beside neutral values | low |
| `collaborative_work/persistence.py` imports the PostgreSQL repositories and config | A composition opener; its protocol and repository bundles are typed with neutral ports | low |

### What was read

- Relative imports: 29, all inside their own package. Computed imports: every call site listed; none lets a consumer pick a concrete vendor class outside a registry, factory or catalog. Dotted provider paths held in strings: registry and bootstrap modules only.
- Concrete classes outside `providers` directories: vendor-named classes constructed from another package, and every module importing a third-party library outside `providers` directories. The sites are factories, registries, wiring, openers, or the adapter of that backend. The Docling parsers that the four document handlers construct resolve through the catalog, so they add nothing to A3. Imports of `integrations/_shared` from outside come from the integration registry only.
- Protocols and abstract classes outside `contracts` directories and `contracts.py`: 500 modules, 655 classes; their third-party and provider imports and the identifiers of those classes.
- Vendor names: instead of a name list, the whole vocabulary (about 3300 words from identifiers and short strings) of contract modules and of those classes was read by eye. Words of one or two characters (`s3`, `k8s`) were searched separately in the contract directories only.

### What remains unread

- Data models outside `contracts` directories and `contracts.py` that are not protocols or abstract classes (for example profile models): I do not treat them as contracts and did not read them as such.
- Docstrings were not part of the vocabulary; only those beside a found identifier were read.
- Targets of computed imports that come from runtime data cannot be resolved by reading.

Within these bounds I know no further failing fact for the three rows: the list is A1 to A6, with A5 at two sites.

## Part B: the delivered repairs

Compared with `b495a373f10abb02d249cb781af67e8290e2fd3a`.

### A1, `afs-pkg2-ws` at `257fecd19e64c357b540f8c31d5929921e10e59d`: the fact is no longer true

- `websearch/service/websearch_executor.py` imports no concrete provider and resolves the two defaults through the integration catalog (`integrations/registry/web_search_resolution.py`). The LangGraph node takes that default. Outside the provider packages I found no other construction of the two classes.
- New fact for a WP-H row: none found. The two default slugs sit in registry composition and explicit injection stays. The two new protocols in `integrations/contracts/search_provider.py` have one member each, name no vendor, and return `object` that the resolver narrows. It is the only search resolver.
- Behaviour (that the catalog builds both providers) was not exercised here.

### A2, `afs-pkg2-rd` at `e9e59974f2f6845c4c16d83e694590a9ee65d4e6`: the fact is no longer true

- `contracts/external_operation_redrive_trusted_effect_contracts.py` is removed; its declarations and tables are in `runtime/external_operations/redrive_trusted_effect_bindings.py`, which imports contracts only. The remaining effect-binding contract names no tool or provider.
- The public-contract boundary test now rejects those ids and effect declarations in any contract module; it adds a check and removes none.
- New fact for a WP-H row: none found. No shim or second copy is left; both typing baselines only drop the removed module and update one hash and count.

### Rows named in the second leg as needing a read of the repair delta

CTR-03, TYP-02, CTR-05 and BND-05 stay WOULD PASS over these two heads; CMP-08 stays NOT DETERMINABLE for the unchanged reason. The A3, A4 and A5 units were not read.

## Limits

Static reading only; no test, pytest, gate or replay run. Scans ran in my own worktree on a `git archive` export of G2. Outside my rows, seen in passing: the issue-tracker integration classes name the search argument `query` while the protocol names it `jql`.
