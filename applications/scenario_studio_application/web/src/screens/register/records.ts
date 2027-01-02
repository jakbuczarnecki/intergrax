// Reading the register and what a declared reuse has to name. The service judges whether the reuse holds.
import type { Schemas } from "../shared/api";
import { versionRef } from "../shared/authoring";
import { listArtifacts, listScenarios, readVersion, type Door } from "../shared/reads";

export type Entry = Schemas["RegisteredScenario"];
export type Used = Schemas["UsedIntegration"];
export type Gap = Schemas["RegisterGap"];

export interface Register {
  complete: boolean;
  scenarios: Entry[];
  gaps: Gap[];
  workItems: Record<string, string>;
}

/** A connection qualified in an approved scenario, which another scenario may declare to reuse. */
export interface Source {
  key: string;
  scenarioId: string;
  used: Used;
}

type Stored = Parameters<typeof versionRef>[0];

type Qualification = Stored & {
  system_id: string;
  connection_ref: string;
  data_origin: Schemas["DeclareUseCommand"]["data_origin"];
};

export async function readRegister(door: Door): Promise<Register> {
  const found: Register = { complete: true, scenarios: [], gaps: [], workItems: {} };
  let after: string | null = null;
  do {
    const { record }: { record: Schemas["RegisterPageView"] } = await door.client.call(
      "register_read",
      { workspace_id: door.workspace, after_scenario_id: after, limit: 50 },
      { workspace: door.workspace },
    );
    found.complete = record.complete;
    found.scenarios.push(...record.scenarios);
    found.gaps.push(...record.gaps);
    after = record.next_after_scenario_id;
  } while (after);
  do {
    const page: Awaited<ReturnType<typeof listScenarios>> = await listScenarios(door, after);
    for (const item of page.scenarios) {
      found.workItems[item.scenario_id] = item.work_item_id;
    }
    after = page.next_after_scenario_id;
  } while (after);
  return found;
}

export function sourcesFor(entries: readonly Entry[], scenarioId: string): Source[] {
  return entries
    .filter((entry) => entry.scenario_id !== scenarioId)
    .flatMap((entry) =>
      entry.integrations
        .filter((used) => used.basis === "QUALIFIED_HERE" && used.approved)
        .map((used) => ({
          key: `${entry.scenario_id}|${used.system_id}|${used.connection_ref}`,
          scenarioId: entry.scenario_id,
          used,
        })),
    );
}

/** The current inventory of the scenario and the current qualification of the source, or what is missing. */
export async function namedByUse(door: Door, scenarioId: string, source: Source) {
  const own = await listArtifacts(door, scenarioId);
  const inventory = own.find((item) => item.kind === "system-inventory");
  if (!inventory) {
    return "noInventory" as const;
  }
  const inventoryRecord = await readVersion<Stored>(door, scenarioId, inventory.artifact_id, inventory.latest_version);
  const theirs = await listArtifacts(door, source.scenarioId);
  for (const item of theirs.filter((found) => found.kind === "connection-qualification")) {
    const record = await readVersion<Qualification>(door, source.scenarioId, item.artifact_id, item.latest_version);
    if (record.system_id === source.used.system_id && record.connection_ref === source.used.connection_ref) {
      return {
        inventory_ref: versionRef(inventoryRecord),
        qualification_ref: versionRef(record),
        data_origin: record.data_origin,
      };
    }
  }
  return "noQualification" as const;
}
