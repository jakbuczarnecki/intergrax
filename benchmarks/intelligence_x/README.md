# INTELLIGENCE-X reference workload suite (IIS-W1-05)

Evaluation tooling; no product package imports it. Method, custody, metrics and load profiles:
[II-W1-05 workload suite](../../docs/project/maintainers/qualification/intelligence_x/w1/II-W1-05_WORKLOAD_SUITE.md).

```bash
uv run python -m benchmarks.intelligence_x check            # controls, manifests, disjointness, coverage
uv run python -m benchmarks.intelligence_x build-manifests  # after a task change (raise the task version)
uv run python -m benchmarks.intelligence_x load-run --help   # one load profile, single process
```

Judging and evidence tools (none grants a pass by itself; `--help` on each): `judge`, `compare-released`,
`w9-04-claim`, `coverage-evidence`, `evidence-manifest build|verify`. KPI rules: `kpi_rules.json`.

`seal`, `verify-seal`, `log` and `contamination-check` are for the independent custodian only.
All data is synthetic. Never add wave-qualification or held-out content to the repository.
