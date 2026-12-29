// Reads of API v1 shared by the screens. No domain rule: it pages, reads and passes on what the server gave.
import type { SfxClient } from "../../api/client";
import { SfxError } from "../../api/errors";
import type { components } from "../../api/schema.gen";

export type Schemas = components["schemas"];
export type VersionRef = Schemas["ArtifactVersionRef"];
export type Artifact = Schemas["ArtifactSummary"];
export type LifecycleRecord = Schemas["ScenarioLifecycleRecord"];

export interface Scope {
  client: SfxClient;
  workspace: string;
  scenarioId: string;
}

const PAGE = 100;

export async function listArtifacts({ client, workspace, scenarioId }: Scope): Promise<Artifact[]> {
  const found: Artifact[] = [];
  let after: string | null = null;
  do {
    const { record }: { record: Schemas["ArtifactListView"] } = await client.call(
      "list_artifacts",
      { workspace_id: workspace, scenario_id: scenarioId, after_artifact_id: after, limit: PAGE },
      { workspace },
    );
    found.push(...record.artifacts);
    after = record.next_after_artifact_id;
  } while (after);
  return found;
}

export async function listVersions(scope: Scope, artifactId: string): Promise<Schemas["VersionSummary"][]> {
  const { client, workspace, scenarioId } = scope;
  const found: Schemas["VersionSummary"][] = [];
  let after: number | null = 0;
  do {
    const { record }: { record: Schemas["VersionListView"] } = await client.call(
      "list_versions",
      { workspace_id: workspace, scenario_id: scenarioId, artifact_id: artifactId, after_version: after, limit: PAGE },
      { workspace },
    );
    found.push(...record.versions);
    after = record.next_after_version;
  } while (after !== null);
  return found;
}

/** `T` is the record type of the artifact kind the caller named. */
export async function readVersion<T>(scope: Scope, artifactId: string, version: number): Promise<T> {
  const { client, workspace, scenarioId } = scope;
  const answer = await client.call(
    "read_version",
    { workspace_id: workspace, scenario_id: scenarioId, artifact_id: artifactId, version },
    { workspace },
  );
  return answer.record as T;
}

export function ofKind(artifacts: readonly Artifact[], kind: string): Artifact[] {
  return artifacts.filter((item) => item.kind === kind);
}

/** The last segment of `sfx:<scenario>:<kind>:<part>` (ADR-SFX-002 D6); the lists carry no separate id field. */
export function idPart(artifactId: string): string {
  return artifactId.split(":")[3] ?? "";
}

/** Latest version of every artifact of one kind. */
export async function latestOfKind<T>(scope: Scope, artifacts: readonly Artifact[], kind: string): Promise<T[]> {
  const found: T[] = [];
  for (const item of ofKind(artifacts, kind)) {
    found.push(await readVersion<T>(scope, item.artifact_id, item.latest_version));
  }
  return found;
}

/** The newest lifecycle record: the one source of the state shown on every screen. */
export async function lifecycleHead(scope: Scope, artifacts?: readonly Artifact[]): Promise<LifecycleRecord | null> {
  const all = artifacts ?? (await listArtifacts(scope));
  const [head] = await latestOfKind<LifecycleRecord>(scope, all, "lifecycle");
  return head ?? null;
}

/** RFC 8785 form of a request: plain JSON data only (no floats are sent by these screens). */
function canonical(value: unknown): string {
  if (Array.isArray(value)) {
    return `[${value.map(canonical).join(",")}]`;
  }
  if (typeof value === "object" && value !== null) {
    const record = value as Record<string, unknown>;
    const members = Object.keys(record)
      .sort()
      .map((key) => `${JSON.stringify(key)}:${canonical(record[key])}`);
    return `{${members.join(",")}}`;
  }
  return JSON.stringify(value);
}

/**
 * Some query operations take a sealed record: the sender states the digest of the request and the server
 * checks it. This is transport encoding; every field of the request must be present, null included.
 */
export async function seal<T extends object>(request: T): Promise<T & { canonical_digest: string }> {
  const bytes = new TextEncoder().encode(canonical(request));
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  const hex = Array.from(new Uint8Array(hash), (byte) => byte.toString(16).padStart(2, "0")).join("");
  return { ...request, canonical_digest: `sha256:${hex}` };
}

export function asSfxError(error: unknown): SfxError {
  return error instanceof SfxError
    ? error
    : new SfxError("client.screen", "The screen could not show the server's answer.", 0);
}

export function notFound(error: unknown): boolean {
  return error instanceof SfxError && error.code === "sfx.persistence.not_found";
}
