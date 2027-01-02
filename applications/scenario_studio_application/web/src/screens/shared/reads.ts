// The read operations of API v1 that the screens share. No rule of the domain is applied here.
import type { SfxClient } from "../../api/client";
import { SfxError } from "../../api/errors";
import { sharedTexts } from "../../language/catalog/shared";
import { ScreenError } from "./screenError";
import { wordsIn } from "./words";
import type { ArtifactRef, ArtifactSummary, ScenarioSummary, VersionSummary } from "./types";

export interface Door {
  client: SfxClient;
  workspace: string;
}

export async function listScenarios(door: Door, after: string | null) {
  const { record } = await door.client.call(
    "list_scenarios",
    { workspace_id: door.workspace, after_scenario_id: after, limit: 50 },
    { workspace: door.workspace },
  );
  return record;
}

/** The server's summary of one scenario; the list is the only read that gives its state. */
export async function findScenario(door: Door, scenarioId: string): Promise<ScenarioSummary | null> {
  let after: string | null = null;
  do {
    const page: Awaited<ReturnType<typeof listScenarios>> = await listScenarios(door, after);
    const found = page.scenarios.find((item) => item.scenario_id === scenarioId);
    if (found) {
      return found;
    }
    after = page.next_after_scenario_id;
  } while (after);
  return null;
}

export async function listArtifacts(door: Door, scenarioId: string): Promise<ArtifactSummary[]> {
  const found: ArtifactSummary[] = [];
  let after: string | null = null;
  do {
    const { record }: { record: { artifacts: ArtifactSummary[]; next_after_artifact_id: string | null } } =
      await door.client.call(
        "list_artifacts",
        { workspace_id: door.workspace, scenario_id: scenarioId, after_artifact_id: after, limit: 50 },
        { workspace: door.workspace },
      );
    found.push(...record.artifacts);
    after = record.next_after_artifact_id;
  } while (after);
  return found;
}

export async function readVersion<T>(door: Door, scenarioId: string, artifactId: string, version: number) {
  const { record } = await door.client.call(
    "read_version",
    { workspace_id: door.workspace, scenario_id: scenarioId, artifact_id: artifactId, version },
    { workspace: door.workspace },
  );
  return record as unknown as T;
}

/** The newest version of one kind, or `null` when the scenario has none. */
export async function readLatest<T>(door: Door, scenarioId: string, artifacts: ArtifactSummary[], kind: string) {
  const artifact = artifacts.find((item) => item.kind === kind);
  return artifact ? readVersion<T>(door, scenarioId, artifact.artifact_id, artifact.latest_version) : null;
}

export async function listVersions(door: Door, scenarioId: string, artifactId: string) {
  const found: VersionSummary[] = [];
  let after: number | null = 0;
  do {
    const { record }: { record: { versions: VersionSummary[]; next_after_version: number | null } } =
      await door.client.call(
        "list_versions",
        { workspace_id: door.workspace, scenario_id: scenarioId, artifact_id: artifactId, after_version: after, limit: 50 },
        { workspace: door.workspace },
      );
    found.push(...record.versions);
    after = record.next_after_version;
  } while (after !== null);
  return found;
}

/** The server's reference of the newest version of one artifact. */
export async function latestRef(door: Door, scenarioId: string, artifactId: string): Promise<ArtifactRef> {
  const last = (await listVersions(door, scenarioId, artifactId)).at(-1)?.artifact_ref;
  if (!last) {
    throw new ScreenError("sfx.persistence.not_found", (language) => sharedTexts[language].noVersion, 404);
  }
  return last;
}

const MOVED_ON = new Set(["client.stale_version", "sfx.persistence.conflict", "sfx.discovery.stale_question", "sfx.map.proposal_changed", "sfx.links.stale_specification"]);

/** Runs one write; refused because the stored version moved on, the screen reads it again, so a retry can succeed. */
export async function orReload<T>(reload: () => void, work: () => Promise<T>): Promise<T> {
  try {
    return await work();
  } catch (error) {
    if (error instanceof SfxError && MOVED_ON.has(error.code)) {
      reload();
    }
    throw error;
  }
}

/** Refuses an action on a version that is no longer the newest one; run it inside `orReload`. */
export async function requireCurrent(door: Door, scenarioId: string, kind: string, digest: string | null) {
  const artifacts = await listArtifacts(door, scenarioId);
  const artifact = artifacts.find((item) => item.kind === kind);
  const current = artifact ? (await latestRef(door, scenarioId, artifact.artifact_id)).canonical_digest : null;
  if (current !== digest) {
    throw new ScreenError(
      "client.stale_version",
      (language) => sharedTexts[language].changedSinceLoad(wordsIn(language).kindWords(kind).toLowerCase()),
      409,
    );
  }
}
