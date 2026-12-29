// Shows the content of a stored record, and opens the exact version a reference names.
import { useState } from "react";
import { Button } from "../../components/Button";
import { Dialog } from "../../components/Dialog";
import { Digest } from "../../components/Digest";
import { listArtifacts, listVersions, readVersion, type Scope, type VersionRef } from "./api";
import { useLoad, useScope } from "./hooks";
import { Load, NotAvailable, Tech } from "./parts";
import { label, words } from "./words";

/** The kinds `sfx.read_version` answers for. */
const READABLE = new Set([
  "lifecycle",
  "problem-statement",
  "discovery",
  "specification",
  "capability-resolution",
  "integration-plan",
  "blueprint",
  "test-plan",
  "qualification",
  "admission-dossier",
]);

export function Fields({ value }: { value: unknown }) {
  if (Array.isArray(value)) {
    return value.length === 0 ? (
      <span className="muted">none</span>
    ) : (
      <ul>
        {value.map((item, index) => (
          <li key={index}>
            <Fields value={item} />
          </li>
        ))}
      </ul>
    );
  }
  if (typeof value === "object" && value !== null) {
    return (
      <dl>
        {Object.entries(value).map(([name, item]) => (
          <div key={name}>
            <dt>{label(name)}</dt>
            <dd>
              <Fields value={item} />
            </dd>
          </div>
        ))}
      </dl>
    );
  }
  if (value === null || value === undefined) {
    return <span className="muted">not recorded</span>;
  }
  return <>{typeof value === "string" ? words(value) : String(value)}</>;
}

type Target = VersionRef | string;

type Opened = { found: true; record: Record<string, unknown>; version: number } | { found: false; why: string };

/** A digest, alone or at the end of `sfx-record:<schema>:<digest>`. */
function digestOf(reference: string): string | undefined {
  return /^(?:sfx-record:[^:]+:)?(sha256:[0-9a-f]{64})$/.exec(reference)?.[1];
}

async function open(scope: Scope, target: Target): Promise<Opened> {
  const artifacts = (await listArtifacts(scope)).filter((item) => READABLE.has(item.kind));
  if (typeof target !== "string") {
    if (!artifacts.some((item) => item.artifact_id === target.artifact_id)) {
      return { found: false, why: "The API has no operation that reads a record of this kind." };
    }
    const record = await readVersion<Record<string, unknown>>(scope, target.artifact_id, target.version);
    return record["canonical_digest"] === target.canonical_digest
      ? { found: true, record, version: target.version }
      : { found: false, why: "The stored content does not match the digest of the reference, so it is not shown." };
  }
  const digest = digestOf(target);
  if (digest) {
    for (const artifact of artifacts) {
      const match = (await listVersions(scope, artifact.artifact_id)).find(
        (item) => item.artifact_ref.canonical_digest === digest,
      );
      if (match) {
        return open(scope, match.artifact_ref);
      }
    }
  }
  return { found: false, why: "The API has no operation that opens evidence of this kind." };
}

function Content({ scenarioId, target }: { scenarioId: string; target: Target }) {
  const scope = useScope(scenarioId);
  const state = useLoad(JSON.stringify([scenarioId, target]), () => open(scope, target));
  return (
    <Load state={state} label="the record">
      {(opened) =>
        opened.found ? (
          <>
            <p>
              Content of version {opened.version} <Digest value={String(opened.record["canonical_digest"])} />
            </p>
            <Fields value={opened.record} />
            <Tech>
              <pre>{JSON.stringify(opened.record, null, 2)}</pre>
            </Tech>
          </>
        ) : (
          <NotAvailable what="Content" why={opened.why} />
        )
      }
    </Load>
  );
}

/** A link named by its meaning; it opens the content or says that there is none. */
export function OpenRecord({ scenarioId, target, name }: { scenarioId: string; target: Target; name: string }) {
  const [shown, setShown] = useState(false);
  return (
    <>
      <Button onClick={() => setShown(true)}>{name}</Button>
      <Dialog open={shown} title={name} onClose={() => setShown(false)}>
        <Content scenarioId={scenarioId} target={target} />
        <Tech>
          <code>{typeof target === "string" ? target : `${target.artifact_id} v${target.version}`}</code>
        </Tech>
      </Dialog>
    </>
  );
}

export function EvidenceLinks({ scenarioId, refs, of }: { scenarioId: string; refs: readonly string[]; of: string }) {
  if (refs.length === 0) {
    return <span className="chip tone-warning">! No evidence</span>;
  }
  return (
    <>
      {refs.map((reference, index) => (
        <OpenRecord
          key={reference}
          scenarioId={scenarioId}
          target={reference}
          name={`Evidence ${index + 1} of ${refs.length} for ${of}`}
        />
      ))}
    </>
  );
}
