# ECS-S2-01: exclusion ids not listed in the PDC-X re-pin fixture (finding V-4)

- Date: 2026-12-31. Item: ECS-S5-42-FIXL. Producer record; it is not an independent verification and not an acceptance.
- Finding: V-4 of `REPIN_8_INDEPENDENT_VERDICT.md`.
- Baseline: `05549f9acb9ecedf910c7470d442bba5d0a27337`.
- Current: `f3a5f1ffef403ed2adc6f5bace265d6f4d9f5868` (branch `ecs-s2-01-fin`).
- Fixture: `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json`, blob `7fdbed55f93e429981463950fa1ec66741a2166f`.
  The fixture is not changed; this record completes it.

## Result

The exclusion id delta between the two revisions is exactly: the fixture's `added_exclusion_ids`, plus the 53 unlisted
current ids below; and the fixture's `removed_exclusion_ids` without its 8 ids that exist in neither tree, plus the 61
unlisted vanished ids below. That is 419 new and 234 gone ids (net 185, the difference of the pins 5510 and 5325).

The 53 unlisted current ids each pair with an unlisted vanished id that differs only in the line number (same module,
call, ordinal and reason). The remaining 8 unlisted vanished ids pair in the same way with the 8 listed removed ids that
exist in neither tree. Ids were compared as (`exclusion_id`, `reason`) pairs; the single reason of the listed leftovers
is `internal_wire_call_not_public_compat_surface`.

## Method

Each tree was built with its own classifier code, in a fresh process. Both runs reproduce the recorded pins (5325 at the
baseline, 5510 at the current revision). The same script at `21aba1987bf2f2e6d4b4dd65bc62e956452e6183` against that
revision's fixture gave 60 unlisted current, 63 unlisted vanished and 3 absent listed ids, the figures of V-4. The counts
differ now because the revision and the fixture are later.

To repeat (Git Bash, repository root checked out at the current revision, the script below saved as `recompute.py`
outside the tracked tree, for example under `.tmp/`; `PY` is the project environment's interpreter):

```text
mkdir -p .tmp/v4/base
git archive 05549f9acb9ecedf910c7470d442bba5d0a27337 | tar -x -C .tmp/v4/base
PY .tmp/v4/recompute.py dump .tmp/v4/base .tmp/v4/base.json
PY .tmp/v4/recompute.py dump . .tmp/v4/head.json
PY .tmp/v4/recompute.py compare .tmp/v4/base.json .tmp/v4/head.json tests/fixtures/compat_x/repin_pdc_x_p7_delta.json
```

```python
"""usage: recompute.py dump TREE OUT.json | recompute.py compare BASE.json HEAD.json FIXTURE.json"""

import collections
import json
import re
import sys
from pathlib import Path


def dump(tree: str, out: str) -> None:
    root = Path(tree).resolve()
    sys.path.insert(0, str(root))
    import intergrax
    from tests.qualification.compat_x import _compat_x_closed_world as cw

    assert Path(intergrax.__file__).resolve().is_relative_to(root), intergrax.__file__
    assert Path(cw.__file__).resolve().is_relative_to(root), cw.__file__
    rows = sorted([e.exclusion_id, e.reason] for e in cw.build_closed_world_report().exclusions)
    Path(out).write_text(json.dumps(rows), encoding="utf-8")
    print("exclusions", len(rows), "unique", len({tuple(r) for r in rows}))


def compare(base_file: str, head_file: str, fixture_file: str) -> None:
    def load(name: str) -> object:
        return json.loads(Path(name).read_text(encoding="utf-8"))

    base = {tuple(r) for r in load(base_file)}
    head = {tuple(r) for r in load(head_file)}
    fixture = load(fixture_file)
    added = {(r["id"], r["reason"]) for r in fixture["added_exclusion_ids"]}
    removed = {(r["id"], r["reason"]) for r in fixture["removed_exclusion_ids"]}
    new, gone = head - base, base - head
    groups = {
        "Unlisted current ids": new - added,
        "Unlisted vanished ids": gone - removed,
        "Listed as removed, absent from both trees": removed - gone,
    }

    def key(item: tuple) -> tuple:
        return (re.sub(r":\d+:(\d+)$", r":\1", item[0]), item[1])

    current, vanished, phantom = (collections.Counter(map(key, v)) for v in groups.values())
    print("base", len(base), "head", len(head), "new", len(new), "gone", len(gone))
    print("listed added", len(added), "listed removed", len(removed), "listed added but not new", len(added - new))
    print("every unlisted current id pairs with a vanished one:", not (current - vanished))
    print("the remaining vanished ids pair with the absent listed ids:", (vanished - current) == phantom)
    print("reasons", sorted({r for v in groups.values() for _, r in v}))
    for title, items in groups.items():
        print(f"\n### {title} ({len(items)})\n\n```text")
        print("\n".join(sorted(i for i, _ in items)))
        print("```")


if __name__ == "__main__":
    {"dump": dump, "compare": compare}[sys.argv[1]](*sys.argv[2:])
```

## Output summary

```text
base 5325 head 5510 new 419 gone 234
listed added 366 listed removed 181 listed added but not new 0
every unlisted current id pairs with a vanished one: True
the remaining vanished ids pair with the absent listed ids: True
reasons ['internal_wire_call_not_public_compat_surface']
```

## Ids

### Unlisted current ids (53)

```text
exclusion.wire.intergrax.applications._shared.profile_resolution.persistence.py::module_level.model_dump_json:65:3
exclusion.wire.intergrax.applications._shared.profile_resolution.persistence.py::module_level.model_dump_json:73:4
exclusion.wire.intergrax.applications._shared.profile_resolution.persistence.py::module_level.model_validate:126:2
exclusion.wire.intergrax.applications._shared.profile_resolution.persistence.py::module_level.model_validate:99:1
exclusion.wire.intergrax.applications._shared.registry_projection.py::module_level.model_dump:167:1
exclusion.wire.intergrax.applications._shared.registry_projection.py::module_level.model_dump:205:6
exclusion.wire.intergrax.applications._shared.registry_projection.py::module_level.model_dump:206:7
exclusion.wire.intergrax.applications._shared.registry_projection.py::module_level.model_dump:213:2
exclusion.wire.intergrax.applications._shared.registry_projection.py::module_level.model_dump:214:3
exclusion.wire.intergrax.applications._shared.registry_projection.py::module_level.model_dump:215:4
exclusion.wire.intergrax.applications._shared.registry_projection.py::module_level.model_dump:228:5
exclusion.wire.intergrax.contracts.capability_metering.usage_event.py::module_level.model_validate:147:1
exclusion.wire.intergrax.contracts.declarative_hitl.py::module_level.model_dump:97:1
exclusion.wire.intergrax.contracts.delegated_execution_provider.py::module_level.model_dump:342:1
exclusion.wire.intergrax.contracts.execution_evidence.boundary_event.py::module_level.model_dump:155:1
exclusion.wire.intergrax.contracts.execution_evidence.boundary_event.py::module_level.model_dump:221:2
exclusion.wire.intergrax.contracts.execution_evidence.boundary_event.py::module_level.model_validate:238:3
exclusion.wire.intergrax.contracts.execution_evidence.boundary_event.py::module_level.model_validate:240:4
exclusion.wire.intergrax.contracts.runtime_policy_bundle.py::module_level.model_dump:86:1
exclusion.wire.intergrax.contracts.runtime_policy_bundle.py::module_level.model_validate:113:2
exclusion.wire.intergrax.runtime.attestation.boundary_emitter.py::module_level.model_dump:91:1
exclusion.wire.intergrax.runtime.attestation.boundary_emitter.py::module_level.model_dump:96:2
exclusion.wire.intergrax.runtime.capacity.events.py::module_level.model_dump:108:3
exclusion.wire.intergrax.runtime.capacity.events.py::module_level.model_dump:124:1
exclusion.wire.intergrax.runtime.capacity.events.py::module_level.model_dump:190:2
exclusion.wire.intergrax.runtime.governance.governance_evidence_persistence.py::module_level.model_dump:104:1
exclusion.wire.intergrax.runtime.human.store.py::module_level.model_dump_json:116:1
exclusion.wire.intergrax.runtime.nexus.llm_task_classifier.py::module_level.model_validate:124:1
exclusion.wire.intergrax.runtime.nexus.orchestration.long_running_bridge.py::module_level.model_dump:173:1
exclusion.wire.intergrax.runtime.nexus.uaep.uaep_executor.py::module_level.model_dump:1014:4
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:477:6
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:489:7
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:493:8
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:503:11
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:507:1
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:592:10
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:610:12
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:621:2
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:109:3
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:198:4
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:207:13
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:210:14
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:211:15
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:219:16
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:369:5
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:523:9
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:555:18
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:560:17
exclusion.wire.intergrax.runtime.task.task_run_bridge.py::module_level.model_dump:108:2
exclusion.wire.intergrax.runtime.task.task_run_bridge.py::module_level.model_dump:122:3
exclusion.wire.intergrax.runtime.task.task_run_bridge.py::module_level.model_dump:125:4
exclusion.wire.intergrax.runtime.task.task_run_bridge.py::module_level.model_validate:75:1
exclusion.wire.intergrax.runtime.task_memory.stores.sqlite_task_memory_store.py::module_level.model_dump:68:1
```

### Unlisted vanished ids (61)

```text
exclusion.wire.intergrax.applications._shared.profile_resolution.persistence.py::module_level.model_dump_json:62:3
exclusion.wire.intergrax.applications._shared.profile_resolution.persistence.py::module_level.model_dump_json:70:4
exclusion.wire.intergrax.applications._shared.profile_resolution.persistence.py::module_level.model_validate:123:2
exclusion.wire.intergrax.applications._shared.profile_resolution.persistence.py::module_level.model_validate:96:1
exclusion.wire.intergrax.applications._shared.registry_projection.py::module_level.model_dump:170:1
exclusion.wire.intergrax.applications._shared.registry_projection.py::module_level.model_dump:209:6
exclusion.wire.intergrax.applications._shared.registry_projection.py::module_level.model_dump:212:7
exclusion.wire.intergrax.applications._shared.registry_projection.py::module_level.model_dump:220:2
exclusion.wire.intergrax.applications._shared.registry_projection.py::module_level.model_dump:221:3
exclusion.wire.intergrax.applications._shared.registry_projection.py::module_level.model_dump:222:4
exclusion.wire.intergrax.applications._shared.registry_projection.py::module_level.model_dump:235:5
exclusion.wire.intergrax.contracts.capability_metering.usage_event.py::module_level.model_validate:162:1
exclusion.wire.intergrax.contracts.context_assembly.py::module_level.model_dump:98:1
exclusion.wire.intergrax.contracts.context_assembly.py::module_level.model_validate:66:2
exclusion.wire.intergrax.contracts.context_assembly.py::module_level.model_validate:84:3
exclusion.wire.intergrax.contracts.declarative_hitl.py::module_level.model_dump:96:1
exclusion.wire.intergrax.contracts.delegated_execution_provider.py::module_level.model_dump:343:1
exclusion.wire.intergrax.contracts.execution_evidence.boundary_event.py::module_level.model_dump:160:1
exclusion.wire.intergrax.contracts.execution_evidence.boundary_event.py::module_level.model_dump:228:2
exclusion.wire.intergrax.contracts.execution_evidence.boundary_event.py::module_level.model_validate:245:3
exclusion.wire.intergrax.contracts.execution_evidence.boundary_event.py::module_level.model_validate:247:4
exclusion.wire.intergrax.contracts.runtime_policy_bundle.py::module_level.model_dump:84:1
exclusion.wire.intergrax.contracts.runtime_policy_bundle.py::module_level.model_validate:111:2
exclusion.wire.intergrax.runtime.attestation.boundary_emitter.py::module_level.model_dump:94:1
exclusion.wire.intergrax.runtime.attestation.boundary_emitter.py::module_level.model_dump:99:2
exclusion.wire.intergrax.runtime.capacity.events.py::module_level.model_dump:158:2
exclusion.wire.intergrax.runtime.capacity.events.py::module_level.model_dump:56:3
exclusion.wire.intergrax.runtime.capacity.events.py::module_level.model_dump:76:1
exclusion.wire.intergrax.runtime.governance.governance_evidence_persistence.py::module_level.model_dump:80:1
exclusion.wire.intergrax.runtime.human.store.py::module_level.model_dump_json:124:1
exclusion.wire.intergrax.runtime.long_running.checkpoint_resume_validation.py::module_level.model_validate:342:1
exclusion.wire.intergrax.runtime.long_running.store.py::module_level.model_dump:283:2
exclusion.wire.intergrax.runtime.long_running.store.py::module_level.model_dump:389:3
exclusion.wire.intergrax.runtime.nexus.agents.runtime_request_bridge.py::module_level.model_validate:71:1
exclusion.wire.intergrax.runtime.nexus.llm_task_classifier.py::module_level.model_validate:122:1
exclusion.wire.intergrax.runtime.nexus.orchestration.long_running_bridge.py::module_level.model_dump:154:1
exclusion.wire.intergrax.runtime.nexus.uaep.uaep_executor.py::module_level.model_dump:1003:4
exclusion.wire.intergrax.runtime.nexus.uaep.uaep_executor.py::module_level.model_dump:530:5
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:390:6
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:402:7
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:406:8
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:416:11
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:420:1
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:509:10
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:528:12
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:540:2
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:103:3
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:200:4
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:209:13
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:213:14
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:215:15
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:223:16
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:291:5
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:436:9
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:469:18
exclusion.wire.intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:476:17
exclusion.wire.intergrax.runtime.task.task_run_bridge.py::module_level.model_dump:105:2
exclusion.wire.intergrax.runtime.task.task_run_bridge.py::module_level.model_dump:119:3
exclusion.wire.intergrax.runtime.task.task_run_bridge.py::module_level.model_dump:122:4
exclusion.wire.intergrax.runtime.task.task_run_bridge.py::module_level.model_validate:64:1
exclusion.wire.intergrax.runtime.task_memory.stores.sqlite_task_memory_store.py::module_level.model_dump:66:1
```

### Listed as removed, absent from both trees (8)

```text
exclusion.wire.intergrax.contracts.context_assembly.py::module_level.model_dump:95:1
exclusion.wire.intergrax.contracts.context_assembly.py::module_level.model_validate:67:2
exclusion.wire.intergrax.contracts.context_assembly.py::module_level.model_validate:81:3
exclusion.wire.intergrax.runtime.long_running.checkpoint_resume_validation.py::module_level.model_validate:362:1
exclusion.wire.intergrax.runtime.long_running.store.py::module_level.model_dump:297:2
exclusion.wire.intergrax.runtime.long_running.store.py::module_level.model_dump:403:3
exclusion.wire.intergrax.runtime.nexus.agents.runtime_request_bridge.py::module_level.model_validate:67:1
exclusion.wire.intergrax.runtime.nexus.uaep.uaep_executor.py::module_level.model_dump:541:5
```
