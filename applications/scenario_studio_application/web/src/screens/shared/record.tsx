// Shows the content of a stored record, and opens the exact version a reference names.
import { useState } from "react";
import { DescriptionList, Term } from "../../components/DescriptionList";
import { Disclosure } from "../../components/Disclosure";
import { StatusChip } from "../../components/StatusChip";
import { Button } from "../../components/Button";
import { Dialog } from "../../components/Dialog";
import { Digest } from "../../components/Digest";
import { recordTexts } from "../../language/catalog/record";
import { useLanguage, useTexts } from "../../language/context";
import type { Language } from "../../language/language";
import { perLanguage } from "../../language/perLanguage";
import { listArtifacts, listVersions, notFound, readVersion, type Scope, type VersionRef } from "./api";
import { useLoad, useScope } from "./hooks";
import { Load, NotAvailable, Tech } from "./parts";
import { designWordsIn } from "./designWords";
import { ServerCode } from "./ServerCode";
import { codesIn, openQuestionText } from "./serverCodes";
import { partsIn } from "./summaryParts";
import { label, wordsIn } from "./words";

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
const fieldName = (name: string, partName: (member: string) => string) =>
  partName(name) === name ? label(name) : partName(name);

const asWritten = (text: string) => text;

/** Members that hold what a person or a document says: shown as written, also when the text equals a code. */
const WRITTEN = [
  "answer_text_untrusted",
  "business_objective",
  "concern",
  "constraints",
  "description",
  "domain",
  "evaluation_goal",
  "expected_outcome",
  "measured_by",
  "model",
  "name",
  "objective",
  "problem_text_untrusted",
  "provider",
  "purpose",
  "question_text",
  "role",
  "scenario_slug",
  "settings",
  "statement",
  "tags",
  "text_untrusted",
  "title",
];

type Say = (text: string) => string;

/** How the text of a member is said, where that depends on the member; every other member holds a code or an ID. */
function sayIn(language: Language): (member: string) => Say {
  const { codeText, limitationText, serverText } = codesIn(language);
  const { effectWords } = designWordsIn(language);
  const { words } = wordsIn(language);
  /** A reason is typed by a person or is a code of the service, which has a separator in it and no space. */
  const reasonText = (reason: string) => (/^[a-z]+[_.:]\S+$/.test(reason) ? codeText(reason) : reason);
  const said = new Map<string, Say>([
    ...WRITTEN.map((name) => [name, asWritten] as const),
    ["side_effect", effectWords],
    ["limitations", limitationText],
    ["known_limitations", limitationText],
    ["open_questions", openQuestionText],
    ["reason", reasonText],
    ["rationale", serverText],
    ["message", serverText],
  ]);
  return (member) => said.get(member) ?? words;
}

const SAY = perLanguage(sayIn);

/** Members that hold a code of the service and nothing else. */
const SERVICE_CODES = new Set(["code", "detail_code", "failure_class"]);

/** Maps whose keys are names of other members or of settings: what such an entry holds depends on the map. */
const MAPS = new Set(["field_provenance", "settings"]);

/** `name` is the member the value stands in: it decides whether a text is a code or what a person wrote. */
export function Fields({ value, name = "" }: { value: unknown; name?: string }) {
  const { language } = useLanguage();
  const t = useTexts(recordTexts);
  if (Array.isArray(value)) {
    return value.length === 0 ? (
      <span className="muted">{t.none}</span>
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
            <Term name={fieldName(member, partsIn(language).partName)}>
              <Fields value={item} name={MAPS.has(name) ? name : member} />
            </Term>
          </div>
        ))}
      </DescriptionList>
    );
  }
  if (value === null || value === undefined) {
    return <span className="muted">{t.notRecorded}</span>;
  }
  if (typeof value === "string" && SERVICE_CODES.has(name)) {
    return <ServerCode value={value} codeOnly />;
  }
  if (typeof value === "string") {
    return <>{SAY[language](name)(value)}</>;
  }
  return <>{typeof value === "boolean" ? (value ? t.yes : t.no) : String(value)}</>;
}

type Target = VersionRef | string;

/** Why there is no content, worded when it is shown. */
type Why = (texts: (typeof recordTexts)["en"]) => string;

type Opened =
  | { found: true; record: Record<string, unknown>; version: number }
  | { found: true; text: string; digest: string; shortened: boolean }
  | { found: false; why: Why };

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
      : { found: false, why: (t) => t.noRead };
  }
  const digest = typeof target === "string" ? digestOf(target) : undefined;
  if (typeof target === "string" && !digest) {
    if (EVENT_EVIDENCE.test(target)) {
      return { found: false, why: (t) => t.platformEvent };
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
        return { found: false, why: (t) => t.serviceAnswered((error as Error).message) };
      }
      throw error;
    }
  }
  const artifacts = (await listArtifacts(scope)).filter((item) => READABLE.has(item.kind));
  if (typeof target !== "string") {
    if (!artifacts.some((item) => item.artifact_id === target.artifact_id)) {
      return { found: false, why: (t) => t.noReadOfKind };
    }
    const record = await readVersion<Record<string, unknown>>(scope, target.artifact_id, target.version);
    return record["canonical_digest"] === target.canonical_digest
      ? { found: true, record, version: target.version }
      : { found: false, why: (t) => t.digestMismatch };
  }
  for (const artifact of artifacts) {
    const match = (await listVersions(scope, artifact.artifact_id)).find(
      (item) => item.artifact_ref.canonical_digest === digest,
    );
    if (match) {
      return open(scope, match.artifact_ref);
    }
  }
  return { found: false, why: (t) => t.noDigest };
}

function Content({ scenarioId, target }: { scenarioId: string; target: Target }) {
  const t = useTexts(recordTexts);
  const scope = useScope(scenarioId);
  const state = useLoad(JSON.stringify([scenarioId, target]), () => open(scope, target));
  return (
    <Load state={state} label={t.theRecord}>
      {(opened) =>
        opened.found && "text" in opened ? (
          <>
            <p>
              {t.storedEvidence} <Digest value={opened.digest} />. {t.readAsData}
            </p>
            {opened.shortened ? <p>{t.tooLarge}</p> : null}
            <pre className="user-text">{opened.text}</pre>
          </>
        ) : opened.found ? (
          <>
            <p>
              {t.contentOf(opened.version)} <Digest value={String(opened.record["canonical_digest"])} />
            </p>
            <Fields value={opened.record} />
            <Tech>
              <pre>{JSON.stringify(opened.record, null, 2)}</pre>
            </Tech>
          </>
        ) : (
          <NotAvailable what={t.content} why={opened.why(t)} />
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
  const t = useTexts(recordTexts);
  if (refs.length === 0) {
    return <StatusChip tone="warning" label={t.noEvidence} markInText />;
  }
  const links = refs.map((reference, index) => (
    <OpenRecord
      key={reference}
      scenarioId={scenarioId}
      target={reference}
      name={t.evidence(index + 1, refs.length, of)}
    />
  ));
  return refs.length > LINKS_IN_VIEW ? (
    <Disclosure summary={t.evidenceLinks(refs.length, of)}>{links}</Disclosure>
  ) : (
    <>{links}</>
  );
}
