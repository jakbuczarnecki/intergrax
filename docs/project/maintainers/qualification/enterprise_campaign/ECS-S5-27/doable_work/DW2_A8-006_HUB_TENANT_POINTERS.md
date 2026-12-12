# DW2 A8-006 - tenant and security pointer per domain hub

Item ECS-S5-27-DW2, finding A8-006 (WB02, area record ECS-S5-16). Base revision: `6e0837090cf3301c1fb28e72c70fd3f24b846022`.

## 1. Basis
- Area record: `ECS-S5-16/DISPOSITION_RECORD.md` line 32 and the independent verdict `V_AUD_INDEPENDENT_VERIFICATION.md` line 38 (CONFIRMED): two hubs state no tenant text, three have one out-of-scope mention. Missing input named there: a tenant/security rule section or pointer per hub.
- Counts re-taken on the base revision (`git show <rev>:<hub> | grep -ciE tenant`): REASONING_AND_COGNITION 0, SKILLS 0, CONTEXT_ENGINEERING 1, PLATFORM_FOUNDATION 1, ORCHESTRATION 1. They match the AUD.

## 2. Where the rule already exists (no new rule written)
- `docs/project/architecture/GOVERNED_EXECUTION.md` line 11: every Execution enters governance with canonical identity, tenant/scope and effective authority; also lines 468, 498, 521, 899, 913 (tenant/scope in the shared authority context).
- `docs/project/maintainers/qualification/TENANT_X_CROSS_PLATFORM_TENANT_ISOLATION_CERTIFICATION.md`: the tenant-isolation certification. Its status line lists stage verdicts, including a REJECTED stage and a later one; it is cited as the place of the isolation evidence, not as proof that a requirement is closed.
- The host side of the same boundary: `ARCHITECTURE_OVERVIEW.md` line 124 (the product team owns the required identity and tenant context). Not used in the pointer.

## 3. Pointer line added to each of the five hubs (appended at end of file, CRLF as in the file)
```
> **Tenant and security:** the cross-cutting tenant and security rules are not stated in this hub. Tenant/scope enters governance with every Execution (see [`GOVERNED_EXECUTION.md`](GOVERNED_EXECUTION.md)); cross-platform tenant isolation is certified (TENANT-X scope) in [`TENANT_X_CROSS_PLATFORM_TENANT_ISOLATION_CERTIFICATION.md`](../maintainers/qualification/TENANT_X_CROSS_PLATFORM_TENANT_ISOLATION_CERTIFICATION.md).
```
Files: `docs/project/architecture/{REASONING_AND_COGNITION,CONTEXT_ENGINEERING,PLATFORM_FOUNDATION,ORCHESTRATION,SKILLS}.md`. Each diff is 2 added lines (blank line plus pointer). Both link targets exist on this revision.

## 4. What is not done
- A hub-owned tenant/security rule section is a domain content decision (what each domain must state). The pointer only points to the rule that exists. Whether a pointer satisfies "a rule section or pointer per hub" for A8-006 is for the Domain owners and PROD-Q; the finding stays an exact blocker until they accept it.
- No link checker or test was run on these edits; the documentation gates in `igx_gov prepush` cover them.

## 5. Withdrawn sentence
- The first version of the pointer opened with "this hub states no tenant or security rule of its own". That sentence was withdrawn after the independent verdict (`DW2_INDEPENDENT_VERDICT.md` F1, F1b, F2): it is false for CONTEXT_ENGINEERING and borderline for SKILLS and PLATFORM_FOUNDATION. The pointer in section 3 is the corrected text; it adds the qualifier "(TENANT-X scope)" to "certified".
