# DW2 A7-037: skip sites compared with the EBH-7 skip register

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S5-27-DW2.
Revision: `6e0837090cf3301c1fb28e72c70fd3f24b846022`. Rows: `DW2_A7-037_SKIP_SITES.jsonl` (one per static skip site: file, line, kind, test node, reason, condition, in-register flags, `owner_recorded`, and for every site outside the register a `proposed_register_entry`).
Existing register: `tests/qualification/ebh_7/_ebh7_skip_disposition_register.py` (9 records; docstring `:3-9` scopes it to the nine `pytest.skip` outcomes of GHA L3 run `41231430749`; fields: node_id, skip_reason, skip_source, requirement, mandatory, disposition, evidence_nodes, evidence_documents, source_sha, justification, audit_status). It has no owner field. Mirror: `docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md` (rendered, checked by `test_register_document_matches_renderer`).

## Method

Static AST scan (script in the appendix) over the three trees the AUD used: `tests/qualification`, `tests/unit/architecture`, `tests/unit/runtime/architecture`, tracked `.py` files only. Counted: `pytest.skip(...)`, `pytest.mark.skip|skipif|xfail`, `pytest.importorskip`. Condition = `skipif` expression or the nearest enclosing `if` test. "In register" = the file path appears in the register source. No test was run: whether a site fires at run time is not established here (the AUD named the missing run-time inventory as a gap; it is not produced here).

## Result

| Measure | Value |
|---|---|
| Static sites found (measured at `6e0837090cf3301c1fb28e72c70fd3f24b846022`; a newer tree gives different numbers, F4) | 168 in 132 files (151 `pytest.skip`, 14 `importorskip`, 3 `skipif`, 0 `xfail`) |
| Of these not real sites | 2 (`pytest.skip.Exception` inside `pytest.raises`, `dist_scale_x/test_dist_scale_x_review_defects.py:319,577`) |
| Sites under `tests/qualification/ebh_7/` (EBH-7) | 4 in 3 files |
| EBH-7 sites covered by the register | 4 of 4 (W6 `:27`, `:29`, W7 `:25`, W9 `:26`; the register's 9 records cover them as parametrized nodes) |
| Sites outside the register | 164, of which 162 real sites, in 129 files |
| Owner recorded for any site | none (neither the register nor a marker carries an owner field) |

Difference to the AUD count (150 markers in 121 files, 118 outside): this scan also counts `importorskip` (14, which the probe left out) and uses `git ls-files`, so the numbers are not expected to match; the order of magnitude and the coverage statement agree.

### EBH-7 open skips (the four sites)

| Test node | Reason (from source) | Condition | Register record |
|---|---|---|---|
| `tests/qualification/ebh_7/test_ebh_7_w6_tenant_e2e_behavioral_gates.py::test_ebh7_w6_tenant_e2e_executes_registered_proof` `:27` | async/governed_execution proofs run in tenant_platform_e2e module | scenario routed to the platform module | `EBH7-TEN-E2E-04`, `-11` (routed) |
| same node `:29` | proof requires tmp_path, run in dedicated fixture test | `proof_needs_tmp_path` scenarios | `EBH7-TEN-E2E-07`, `-14` and the remaining tmp_path scenarios (register `_TMP_W6_REASON`) |
| `tests/qualification/ebh_7/test_ebh_7_w7_cross_domain_behavioral_gates.py::test_ebh7_w7_cross_domain_executes_registered_proof` `:25` | proof requires tmp_path | `proof_needs_tmp_path` scenarios | cross-domain records (e.g. `EBH7-XDM-010`) |
| `tests/qualification/ebh_7/test_ebh_7_w9_dossier_gates.py::test_ebh7_w9_proof_staging_dir_exists` `:26` | gitignored local proof staging (.tmp/) absent in a clean checkout; not replayable evidence | `.tmp/` staging path missing | local-staging record (`SKIP_LOCAL_STAGING_ONLY`) |

The register is held in sync with these sites by `test_register_covers_every_routed_skip_path_in_gate_sources` and the line-match check (`test_ebh_7_b6_junit_skip_disposition_gates.py:418-422`, `:454`). No EBH-7 skip site lacks a record; the register has no owner column, so "owner if recorded" is: not recorded anywhere.

### Sites outside the register (the 162 real sites)

| Tree | Sites |
|---|---|
| `tests/qualification/ent_audit_x` | 118 |
| `tests/qualification/prod_q` | 11 |
| `tests/qualification/pdc_x` | 10 |
| `tests/qualification/dist_scale_x` | 6 real (+2 non-sites) |
| `tests/qualification/trace_x` | 5 |
| `tests/unit/runtime/architecture` | 4 |
| `state_x` 3, `ebh_5` 1, `evol_x` 1, `harness_01` 1, `multiplayer` 1, `tests/unit/architecture` 1 | 8 |

Proposed register entry per site: the `proposed_register_entry` object in each JSONL row, with `node_id`, `skip_reason`, `skip_source` (file:line kind), `condition`, `owner = UNRECORDED`, `disposition = UNDECIDED (owner decision)`. The register type `SkipDispositionRecord` additionally needs `requirement`, `mandatory`, `evidence_nodes`, `evidence_documents`, `source_sha`, `justification`, `audit_status`; those are judgements and are not filled.

## What remains

- Owner decision (EBH-7 skip-register owner): whether skips outside EBH-7 with a stated reason need register rows at all (the register's own scope is the nine L3 skips), and the disposition and owner of each. Not decided here.
- Not produced: a run-time skip inventory (junit `skipped` nodes) at one revision. Running the three trees is outside this item's test budget.

## Appendix: scanner (python -I script.py out.jsonl, at the revision above)

```python
import ast, json, sys, subprocess, pathlib
rev = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
bases = ("tests/qualification","tests/unit/architecture","tests/unit/runtime/architecture")
reg_path = "tests/qualification/ebh_7/_ebh7_skip_disposition_register.py"
reg_text = pathlib.Path(reg_path).read_text(encoding="utf-8")
files = subprocess.check_output(["git","ls-files","--"]+[b+"/" for b in bases],text=True).split()
files = [f for f in files if f.endswith(".py")]
def kw(call,names):
    for k in call.keywords:
        if k.arg in names: return ast.unparse(k.value)
    return None
rows=[]
for f in sorted(files):
    src = pathlib.Path(f).read_text(encoding="utf-8",errors="replace")
    try: tree = ast.parse(src)
    except SyntaxError: continue
    parents={}
    for n in ast.walk(tree):
        for c in ast.iter_child_nodes(n): parents[id(c)]=n
    def enclosing(n):
        names=[]; cur=parents.get(id(n))
        while cur is not None:
            if isinstance(cur,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)): names.append(cur.name)
            cur=parents.get(id(cur))
        return "::".join(reversed(names)) or "<module>"
    for n in ast.walk(tree):
        if not isinstance(n,ast.Attribute): continue
        txt=ast.unparse(n)
        if n.attr in ("skip","skipif","xfail") and (txt.startswith("pytest.mark.") or txt=="pytest.skip"): kind=txt
        elif txt=="pytest.importorskip": kind=txt
        else: continue
        par=parents.get(id(n)); call=par if isinstance(par,ast.Call) and par.func is n else None
        reason=cond=None
        if call is not None:
            reason=kw(call,("reason","msg"))
            if reason is None and kind in("pytest.skip","pytest.importorskip") and kind=="pytest.skip" and call.args: reason=ast.unparse(call.args[0])
            if kind=="pytest.importorskip" : reason = kw(call,("reason",)) or "importorskip("+ast.unparse(call.args[0])+")" if call.args else None
            if kind.endswith("skipif") and call.args: cond=ast.unparse(call.args[0])
            if kind.endswith("xfail") and call.args: cond=ast.unparse(call.args[0])
        if cond is None:
            cur=parents.get(id(n))
            while cur is not None and not isinstance(cur,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Module)):
                if isinstance(cur,ast.If): cond="if "+ast.unparse(cur.test)[:200]; break
                if isinstance(cur,ast.Try): cond="try/except guard"; break
                cur=parents.get(id(cur))
        node = f+"::"+enclosing(n)
        in_reg_node = node.split("::",1)[1] in reg_text if "::" in node else False
        rows.append({"file":f,"line":n.lineno,"kind":kind,"test_node":node,"reason":reason,"condition":cond,
          "ebh7_tree":f.startswith("tests/qualification/ebh_7/"),
          "file_named_in_register":f in reg_text or f.rsplit("/",1)[-1] in reg_text,
          "function_named_in_register":in_reg_node,
          "owner_recorded":None,"revision":rev})
        rows[-1]["proposed_register_entry"]=None if rows[-1]["file_named_in_register"] else {"node_id":rows[-1]["test_node"],"skip_reason":rows[-1]["reason"],"skip_source":f"{f}:{rows[-1]['line']} {kind}","condition":rows[-1]["condition"],"owner":"UNRECORDED","disposition":"UNDECIDED (owner decision)"}
open(sys.argv[1],"w",encoding="utf-8",newline="\n").write("".join(json.dumps(r,sort_keys=True)+"\n" for r in rows))
import collections
print(len(rows), len({r["file"] for r in rows}))
print("ebh7", sum(r["ebh7_tree"] for r in rows), len({r["file"] for r in rows if r["ebh7_tree"]}))
print(collections.Counter(r["kind"] for r in rows))
print("file named in reg", sum(r["file_named_in_register"] for r in rows), "func named", sum(r["function_named_in_register"] for r in rows))
print("no reason", sum(1 for r in rows if not r["reason"]))

```
