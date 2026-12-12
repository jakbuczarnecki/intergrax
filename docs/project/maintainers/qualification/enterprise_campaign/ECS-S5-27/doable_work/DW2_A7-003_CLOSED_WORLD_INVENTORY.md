# DW2 A7-003: closed-world inventory for DG-001, DG-002 and OPEN-BP-01

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S5-27-DW2.
Revision: `6e0837090cf3301c1fb28e72c70fd3f24b846022` (origin/development). Machine-readable rows: `DW2_A7-003_INVENTORY.jsonl` (one row per token and file: path, line count, class, revision).

## Method (reproducible)

World = every tracked text file at the revision, minus two excluded trees: `agent-env/plans` (pasted plan transcripts, not records) and `docs/project/maintainers/qualification/enterprise_campaign` (this campaign's own records, which quote the ids).

```text
git grep -cIE "(^|[^A-Za-z0-9-])<ID>([^A-Za-z0-9]|$)" -- . ':!agent-env/plans' ':!docs/project/maintainers/qualification/enterprise_campaign'
```

The pattern is a token match: the character before the id must not be a letter, digit or `-`, and the character after must not be a letter or digit. So `DG-001B`, `DG-001A` and `DG-0010` are not counted; `DG-001-...` task names are. Files are classified by path prefix (owner register, DG family record, qualification record, architecture doc, other doc, product code, tests, other; rules are in the generator, summarised by the class column). Counts, from the JSONL:

| ID | Files | owner register | DG family records | qualification records | architecture docs | other docs | product code | tests | other trees |
|---|---|---|---|---|---|---|---|---|---|
| DG-001 | 67 | 1 | 19 | 28 | 3 | 1 | 12 | 2 | 1 (`testing_support`) |
| DG-002 | 31 | 1 | 4 | 12 | 1 | 0 | 8 | 5 | 0 |
| OPEN-BP-01 | 112 | 4 | 0 | 100 | 0 | 1 | 0 | 0 | 7 (`governance/` 6, `scripts/` 1) |

## What the closed world shows per ID

### DG-001 (pre-execution / operator startup failure visibility)

- Owner register: `docs/project/maintainers/qualification/DIAGNOSTIC_GAP_LEDGER.md:41` (status line: `PARTIALLY ADDRESSED / ROOT CAUSE LOCALIZED`, qualification result `Partial (DG-001 overall)`).
- Closed sub-slices in the ledger row: DG-001B (R6), DG-001D, DG-001A, DG-001C (limit identified). One remaining surface named: "1 B0-B5-only failures before diagnostic prerequisites" (the ledger row, field `Qualification result after fix`).
- So DG-001 is an existing PARTIAL entry in the sense of FRZ-DEBT-04 (`PARTIAL inside frozen scope = 0`).
- Not named in `ARCH_FREEZE_B2_DEBT_REGISTER_RECONCILIATION.md` (last change `de7d28f01`): confirmed, the file has 30 lines and names none of the three ids.

### DG-002 (diagnostic scope discovery)

- Owner register: `DIAGNOSTIC_GAP_LEDGER.md:65`, status `CLOSED / QUALIFIED`; deferred extensions named in the row: correlation-based discovery (deferred extension), ExecutionId discovery (deferred / not core).
- The row's status is closed, so it is a PARTIAL/DEFERRED entry only through those two named deferrals. Whether the deferrals count as DEFERRED debt inside the frozen scope is a classification the code and records do not settle.

### OPEN-BP-01 (live branch protection on `development` not enabled)

- Definition: `ent_audit_x/OD_ENT_02_COMPENSATING_CONTROL_PACKAGE.md:7`, `ent_audit_x/OD_ENT_02_THREAT_MODEL.md:5`; handoff entry `ent_audit_x/ENT_AUDIT_X_ARCH_FREEZE_HANDOFF.md:48` (owner "repo admin / ARCH-FREEZE", trigger "required ENT checks live on `development`"); residual row `PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md:132`; `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:30-31`; decision record `iiac_evidence/ENT-AUDIT-X/operator_decisions/ENT_AUDIT_X_OD_ENT_02_DECISION_RECORD.md`.
- Verifier text: `scripts/governance/verify_od_ent_02_compensating_control.py:6,32` requires the id in the package.
- Status per records: open limitation carried by the IIAC `PASS_SCOPED` verdict; `FRZ-AUD-10` is `PASS - COMPENSATING (SCOPED)` (`PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md:311`). An earlier plan text (agent-env plan, excluded from the world) noted the package claimed an entry in the handoff; the handoff now carries it (line 48).
- Not named in the B2 reconciliation: confirmed.

## Result and what remains

- The inventory is complete for the stated world and method: all three ids have an owner register entry and a bounded file set; none appears in the B2 reconciliation.
- The doable part (enumeration, locations, statuses as written) is done. Not done, and not mine to decide: whether the three entries are added to the reconciliation or excluded with a reason, and whether DG-002's two deferrals count as DEFERRED debt. Decider: ARCH-FREEZE owner. The reconciliation is an ARCH-FREEZE-owned record; it was not edited.
- Limit: the method finds only literal tokens. A debt entry that names these items without the id would not be found.

## Appendix: generator (python -I script.py out.jsonl, run at the revision above)

```python
import subprocess, re, json, sys, collections
rev = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
excl = [":!agent-env/plans", ":!docs/project/maintainers/qualification/enterprise_campaign"]
toks = ["DG-001","DG-002","OPEN-BP-01"]
rows=[]
for t in toks:
    pat = r"(^|[^A-Za-z0-9-])"+re.escape(t)+r"([^A-Za-z0-9]|$)"
    out = subprocess.run(["git","grep","-cIE",pat,"--","."]+excl,capture_output=True,text=True,encoding="utf-8").stdout
    for line in out.splitlines():
        p,c = line.rsplit(":",1)
        rows.append({"token":t,"path":p,"lines":int(c)})
def cls(p):
    if p.startswith("docs/project/maintainers/qualification/DIAGNOSTIC_GAP_LEDGER.md") : return "owner_register"
    if p.endswith("ENT_AUDIT_X_ARCH_FREEZE_HANDOFF.md") or "OD_ENT_02" in p: return "owner_register"
    if re.search(r"/DG_00[12]", p): return "dg_family_record"
    if "/qualification/" in p: return "qualification_record"
    if p.startswith("docs/project/maintainers/architecture") or p.startswith("docs/project/architecture"): return "architecture_doc"
    if p.startswith("docs/"): return "other_doc"
    if p.startswith(("intergrax","agents","applications")): return "product_code"
    if p.startswith("tests"): return "tests"
    return "other:"+p.split("/")[0]
for r in rows: r["class"]=cls(r["path"]); r["revision"]=rev
open(sys.argv[1],"w",encoding="utf-8",newline="\n").write("".join(json.dumps(r,sort_keys=True)+"\n" for r in sorted(rows,key=lambda r:(r["token"],r["path"]))))
c=collections.Counter((r["token"],r["class"]) for r in rows)
for k in sorted(c): print(k,c[k])
print("files",{t:sum(1 for r in rows if r["token"]==t) for t in toks})
```
