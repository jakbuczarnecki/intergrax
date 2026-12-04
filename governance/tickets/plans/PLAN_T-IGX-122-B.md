# PLAN T-IGX-122-B - triage of four pre-existing test failures

Base: development `3f24b7bdbba173e84004735a81b23fd6ae892cbd`.

Failures:
1. `tests/unit/runtime/governance/test_runtime_context_governance.py::test_runtime_context_requires_governance_in_production_mode`
2. and 3. two tests in `tests/unit/agents/test_reference_harness_strict.py`
4. `tests/unit/runtime/governance/test_gov_x2_r3_post_run_tenant_contract.py::test_gov_x2_r3_03_uaep_propagates_request_tenant`

Hypothesis, unconfirmed until run: 1-3 are refused by strict production tool dependency admission (`cde779f14`) because fixtures configure no `dependency_concurrency_admission`. Cause of 4 is unknown.

Steps:
1. One enumeration run of all four with full tracebacks; this is the RED evidence.
2. Failure 1: if confirmed, give the fixture a valid admission configuration so the governance requirement is what is asserted. Admission order and fail-closed behaviour stay unchanged.
3. Failure 4: attribute from the traceback. A product defect is fixed in the UAEP post-run governance path; test drift is fixed in the test. No assertion is weakened.
4. Failures 2-3 are listed in ARCH-FREEZE lane K1-F item B3: not changed here unless the EC orchestrator confirms they are released to EC.
5. One verification run of the touched test files.

Write set: this plan, the ticket, the two governance test files named above, and for failure 4 only if it is a product defect `intergrax/runtime/nexus/uaep/uaep_executor.py` or `intergrax/runtime/governance/post_run_governance_bridge.py`. Anything else is escalated.
