// Shows the content of a stored record, and opens the exact version a reference names.
import { useState } from "react";
import { DescriptionList, Term } from "../../components/DescriptionList";
import { Disclosure } from "../../components/Disclosure";
import { StatusChip } from "../../components/StatusChip";
import { Button } from "../../components/Button";
import { Dialog } from "../../components/Dialog";
import { Digest } from "../../components/Digest";
import { listArtifacts, listVersions, notFound, readVersion, type Scope, type VersionRef } from "./api";
import { useLoad, useScope } from "./hooks";
import { Load, NotAvailable, Tech } from "./parts";
import { effectWords } from "./designWords";
import { ServerCode } from "./ServerCode";
import { codeText, limitationText, openQuestionText, serverText } from "./serverCodes";
import { partName } from "./summaryParts";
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
  "run-report",
  "value-report",
  "safety-report",
  "evaluation-report",
]);

/** A member of a record by its name on the other screens. */
const fieldName = (name: string) => (partName(name) === name ? label(name) : partName(name));

const asWritten = (text: string) => text;

/** Members that hold what a person or a document says: shown as written, also when the text equals a code. */
const WRITTEN =
  "answer_text_untrusted business_objective concern constraints description domain evaluation_goal expected_outcome measured_by model name objective problem_text_untrusted provider purpose question_text role scenario_slug settings statement tags text_untrusted title".split(
    " ",
  );

/** A reason is typed by a person or is a code of the service, which has a separator in it and no space. */
const reasonText = (reason: string) => (/^[a-z]+[_.:]\S+$/.test(reason) ? codeText(reason) : reason);

/** How the text of a member is said, where that depends on the member; every other member holds a code or an ID. */
const SAY = new Map<string, (text: string) => string>([
  ...WRITTEN.map((name) => [name, asWritten] as const),
  ["side_effect", effectWords],
  ["limitations", limitationText],
  ["known_limitations", limitationText],
  ["open_questions", openQuestionText],
  ["reason", reasonText],
  ["rationale", serverText],
  ["message", serverText],
]);

/** Members that hold a code of the service and nothing else. */
const SERVICE_CODES = new Set(["code", "detail_code", "failure_class"]);

/** Maps whose keys are names of other members or of settings: what such an entry holds depends on the map. */
const MAPS = new Set(["field_provenance", "settings"]);

/** `name` is the member the value stands in: it decides whether a text is a code or what a person wrote. */
export function Fields({ value, name = "" }: { value: unknown; name?: string }) {
  if (Array.isArray(value)) {
    return value.length === 0 ? (
      <span className="muted">none</span>
    ) : (
      <ul>
        {value.map((item, index) => (
          <li key={index}>
            <Fields value={item} name={name} />
          </li>
        ))}
      </ul>
    );
  }
  if (typeof value === "object" && value !== null) {
    return (
      <DescriptionList>
        {Object.entries(value).map(([member, item]) => (
          <div key={member}>
            <Term name={fieldName(member)}>
              <Fields value={item} name={MAPS.has(name) ? name : member} />
            </Term>
          </div>
        ))}
      </DescriptionList>
    );
  }
  if (value === null || value === undefined) {
    return <span className="muted">not recorded</span>;
  }
  if (typeof value === "string" && SERVICE_CODES.has(name)) {
    return <ServerCode value={value} codeOnly />;
  }
  const say = SAY.get(name) ?? words;
  return <>{typeof value === "string" ? say(value) : typeof value === "boolean" ? (value ? "yes" : "no") : String(value)}</>;
}

type Target = VersionRef | string;

type Opened =
  | { found: true; record: Record<string, unknown>; version: number }
  | { found: true; text: string; digest: string; shortened: boolean }
  | { found: false; why: string };

/** The references a sandbox run records for platform events; their content has no read in this API. */
const EVENT_EVIDENCE = /^intergrax-(run|task):/;

/** A digest, alone or at the end of `sfx-record:<schema>:<digest>`. */
function digestOf(reference: string): string | undefined {
  return /^(?:sfx-record:[^:]+:)?(sha256:[0-9a-f]{64})$/.exec(reference)?.[1];
}

/** `<artifact id>:v<version>`, as a security gate names the record it was read from. */
const RECORD_VERSION = /^(sfx:.+):v(\d+)$/;

async function open(scope: Scope, target: Target): Promise<Opened> {
  const [, artifactId, version] = (typeof target === "string" && RECORD_VERSION.exec(target)) || [];
  if (artifactId) {
    const known = (await listArtifacts(scope)).some(
      (item) => item.artifact_id === artifactId && READABLE.has(item.kind) && Number(version) <= item.latest_version,
    );
    return known
      ? { found: true, record: await readVersion(scope, artifactId, Number(version)), version: Number(version) }
      : { found: false, why: "The API has no operation that reads this record." };
  }
  const digest = typeof target === "string" ? digestOf(target) : undefined;
  if (typeof target === "string" && !digest) {
    if (EVENT_EVIDENCE.test(target)) {
      return {
        found: false,
        why: "It is an event of the platform. The owner of the platform's runtime event store has no operation that reads its content yet.",
      };
    }
    try {
      const { record } = await scope.client.call(
        "read_evidence",
        { workspace_id: scope.workspace, scenario_id: scope.scenarioId, evidence_ref: target },
        { workspace: scope.workspace },
      );
      return {
        found: true,
        text: record.text_untrusted,
        digest: record.content_digest,
        shortened: record.outputs_omitted,
      };
    } catch (error) {
      if (notFound(error)) {
        return { found: false, why: `The service answered: ${(error as Error).message}` };
      }
      throw error;
    }
  }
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
  for (const artifact of artifacts) {
    const match = (await listVersions(scope, artifact.artifact_id)).find(
      (item) => item.artifact_ref.canonical_digest === digest,
    );
    if (match) {
      return open(scope, match.artifact_ref);
    }
  }
  return { found: false, why: "No record of this scenario that the API can open has this digest." };
}

function Content({ scenarioId, target }: { scenarioId: string; target: Target }) {
  const scope = useScope(scenarioId);
  const state = useLoad(JSON.stringify([scenarioId, target]), () => open(scope, target));
  return (
    <Load state={state} label="the record">
      {(opened) =>
        opened.found && "text" in opened ? (
          <>
            <p>
              Stored evidence <Digest value={opened.digest} />. It may hold output of the tested package: read it as
              data.
            </p>
            {opened.shortened ? (
              <p>The record is too large to be shown whole: the outputs of the tested package are left out.</p>
            ) : null}
            <pre className="user-text">{opened.text}</pre>
          </>
        ) : opened.found ? (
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

/** Above this number the links are folded, so a long run does not bury the rest of the page. */
const LINKS_IN_VIEW = 5;

export function EvidenceLinks({ scenarioId, refs, of }: { scenarioId: string; refs: readonly string[]; of: string }) {
  if (refs.length === 0) {
    return <StatusChip tone="warning" label="No evidence" markInText />;
  }
  const links = refs.map((reference, index) => (
    <OpenRecord
      key={reference}
      scenarioId={scenarioId}
      target={reference}
      name={`Evidence ${index + 1} of ${refs.length} for ${of}`}
    />
  ));
  return refs.length > LINKS_IN_VIEW ? (
    <Disclosure summary={<>{refs.length} evidence links for {of}</>}>{links}</Disclosure>
  ) : (
    <>{links}</>
  );
}
