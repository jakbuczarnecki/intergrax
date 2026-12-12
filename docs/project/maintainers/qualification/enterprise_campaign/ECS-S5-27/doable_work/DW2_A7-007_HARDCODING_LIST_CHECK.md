# DW2 A7-007: hardcoding list checked against the current tree

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S5-27-DW2.
Revision: `6e0837090cf3301c1fb28e72c70fd3f24b846022`. Rows: `DW2_A7-007_HARDCODING_STATE.jsonl` (76 rows).

The finding: zero-PROHIBITED and zero-duplicate counts are pinned to pre-baseline heads (`a2ed11f0`, `8245b747`, `202239f7`). The hardcoding list is the EBH-6 register: Python SSOT `tests/qualification/ebh_6/_findings_register.py` (`all_hardcoding_findings()`), documented in `EBH_6_CORE_HARDCODING_FINDINGS_REGISTER.md` (snapshot `8cf61e971`, 57 rows) and replayed in `ROADMAP_REPLAY_X_CORE_HARDCODING_FINDINGS_REGISTER.md` (`AUDITED_HEAD a2ed11f0`). The register computes its `evidence_sha` as the current `git rev-parse HEAD` (`_evidence_manifest.py:28`), so it is not a fixed pin; the markdown documents are.

## Method

`uv run python <script> out.jsonl` (script below) imports the register read-only (no test run), counts rows by classification and status, and checks each row against the tree: SQLite rows, whether the cited path exists; provider rows, whether the `DEFAULT_MODEL` constant is still in the adapter with the same value (`git grep -n "DEFAULT_MODEL\s*[:=]" -- intergrax/llm_adapters/providers`); the two tracked-debt rows, by `git grep` of the cited symbol.

## Result (76 rows now, 57 in the markdown snapshot)

| Current state | Rows | Which |
|---|---|---|
| Justified by a registered classification (SQLite touchpoint registry, status RATIFIED, path exists) | 49 | `EBH6-SQLITE-*` (the markdown snapshot said 38; the annex has grown to 49) |
| Justified by the adapter-boundary classification; constant still present with the same value; final dossier text pending | 8 | `EBH6-VBN-PROVIDER-DEFAULT-*` (all 8 constants verified: `claude-3-5-sonnet-latest`, `command-r-plus-08-2024`, `gemini-2.5-flash` x2, `mistral-large-latest`, `llama3.1:latest` x2, `gpt-5-mini`); register status CANDIDATE-RESOLVED, belongs to `T-AF2-VBN-DOSSIER` |
| Gone as described | 1 | `EBH6-DEBT-BND-COMPAT-R3`: the cited `applications/debug_lab_nexus_loop.py` is not tracked; the file now at `intergrax/runtime/execution/debug_lab_nexus_loop.py` imports `EvidencePersistencePort` and has no `RuntimeEventPersistence` import (`git grep`: 0). The register row still carries the old location text. |
| Resolved in the register | 1 | `EBH6-VBN-INVENTORY-REPLAY` (RESOLVED) |
| Still open | 17 | `EBH6-LAYER-01..16`: CANDIDATE-RESOLVED, independent RESOLVED only via Protocol 03; `EBH6-DEBT-Q2-D2`: REQUIRES ARCHITECTURE DECISION, CANDIDATE-RESOLVED, pending E01-PRE-01 / Protocol 03 (files `nexus_loop.py` and `orchestration/nexus_decision_exposure.py` exist, `AuthoritativeDecisionExposure` still used) |

Rows with a `PROHIBITED-*` classification at this revision: 0 of 76 (re-derived from the register, not from the old pins). DUP-X register counters, read from `tests/qualification/dup_x/_findings_register.py` at this revision: unresolved duplicate blockers 0, unresolved shadow authority 0, open gaps 0, open candidates 0, open bypass 0, unclassified candidates 0.

Product drift since the pins (`git diff --name-only <pin> HEAD -- intergrax agents applications`): product files changed from pin to this revision: `a2ed11f0` 1339, `8245b747` 1339, `202239f7` 1344 (AUD at `ce8b857c1`: 1257, 1257, 1262); the register counts above are derived from the register code, not from a diff, so the drift does not make them stale by itself. What this check does not do: a fresh closed-world hardcoding discovery scan (the EBH-6 discovery gate would have to run; that is a test run outside this item's budget).

## What remains

- The 17 open rows need the independent acceptance (Protocol 03) or the ADR decision: EBH-6 hardcoding owner (decision), DUP-X register owner for the DUP side. Not decided here.
- Register upkeep that is not a decision but a record edit in an ARCH-FREEZE/EBH-6-owned file: the stale location text of `EBH6-DEBT-BND-COMPAT-R3` (not edited here, outside the allowed writes).

## Appendix: script

```python
import json,sys,os,subprocess,re,collections
sys.path.insert(0,'.')
from tests.qualification.ebh_6 import _findings_register as r
from tests.qualification.dup_x import _findings_register as d
rev=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
def state(f):
    c=f.classification.value; s=f.status.value; loc=f.location
    if f.finding_id=="EBH6-DEBT-BND-COMPAT-R3":
        return "GONE_AS_DESCRIBED","cited file applications/debug_lab_nexus_loop.py is not tracked; intergrax/runtime/execution/debug_lab_nexus_loop.py has no RuntimeEventPersistence import (git grep: 0)"
    if f.finding_id=="EBH6-DEBT-Q2-D2":
        return "STILL_OPEN","classification REQUIRES ARCHITECTURE DECISION, status CANDIDATE-RESOLVED, notes: pending E01-PRE-01 / Protocol 03 independent acceptance"
    if f.finding_id=="EBH6-VBN-INVENTORY-REPLAY":
        return "RESOLVED_IN_REGISTER","status RESOLVED, classification ALLOWED internal, not production-effective"
    m=re.match(r"(intergrax/llm_adapters/providers/\S+)::(\w+)\.DEFAULT_MODEL = '([^']+)'",loc)
    if m:
        txt=open(m.group(1),encoding="utf-8").read()
        ok=re.search(r"DEFAULT_MODEL\s*=\s*[\"']"+re.escape(m.group(3))+r"[\"']",txt) is not None
        return ("JUSTIFIED_BY_ADAPTER_BOUNDARY_CLASSIFICATION_FINAL_DOSSIER_PENDING" if ok else "CHANGED_RECHECK"),("constant still present with the same value" if ok else "constant differs")+"; register status CANDIDATE-RESOLVED, final text belongs to T-AF2-VBN-DOSSIER"
    if f.finding_id.startswith("EBH6-LAYER"):
        return "STILL_OPEN_PENDING_INDEPENDENT_ACCEPTANCE","status CANDIDATE-RESOLVED; independent RESOLVED only via Protocol 03 (register header)"
    if f.finding_id.startswith("EBH6-SQLITE"):
        p=loc.split()[0]
        return ("JUSTIFIED_BY_RATIFIED_TOUCHPOINT_CLASSIFICATION" if os.path.exists(p) else "GONE_PATH_MISSING"),("path exists; " if os.path.exists(p) else "path missing; ")+"status RATIFIED via EBH-5 SQLite touchpoint registry"
    return "UNCLASSIFIED","-"
rows=[]
for f in r.all_hardcoding_findings():
    s,why=state(f)
    rows.append({"finding_id":f.finding_id,"classification":f.classification.value,"register_status":f.status.value,"location":f.location,"current_state":s,"basis":why,"revision":rev})
out=sys.argv[1]
open(out,"w",encoding="utf-8",newline="\n").write("".join(json.dumps(x,sort_keys=True,ensure_ascii=True)+"\n" for x in rows))
print(len(rows),collections.Counter(x["current_state"] for x in rows))
print("PROHIBITED rows:",sum(1 for x in rows if x["classification"].startswith("PROHIBITED")))
for n in ("count_unresolved_duplicate_blockers","count_unresolved_shadow_authority","count_open_gaps","count_open_candidates","count_open_bypass_unresolved","count_unclassified_candidates"):
    print(n,getattr(d,n)())
```
