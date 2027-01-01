import { useState } from "react";
import { Checkbox } from "../../components/Checkbox";
import { TextArea } from "../../components/TextArea";
import { TextField } from "../../components/TextField";
import { Banner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { Digest } from "../../components/Digest";
import { type Schemas, type Scope } from "../shared/api";
import { CarriedOver, carryOver } from "../shared/CarriedOver";
import { useDraft, useDraftStored } from "../shared/drafts";
import { KnownFailures, Preview } from "../shared/Preview";
import { orReload } from "../shared/reads";
import {
  EDITED_PARTS_STAY,
  NewerInterview,
  OriginMark,
  Origin,
  sourceOf,
  type InterviewState,
  type Sources,
} from "../shared/statements";
import { words } from "../shared/words";
import { useAction } from "../shared/hooks";
import { ActionFeedback } from "../shared/parts";
import { OpenRecord } from "../shared/record";
import { latestBase, type Spec } from "./reads";
import { draftOf, told, inputIn, inputOf, editsOf, type Draft } from "./draft";

function Provenance({ spec, field }: { spec: Spec; field: string }) {
  const value = spec.field_provenance[field];
  return <span className="chip tone-neutral">{value ? words(value) : "Source not recorded"}</span>;
}

export function Editor({
  scope,
  spec,
  interview,
  sources,
  onSaved,
}: {
  scope: Scope;
  spec: Spec;
  interview: InterviewState | null;
  sources: Sources;
  onSaved: () => void;
}) {
  const [stored, setDraft, discard, dirty] = useDraft<Draft>(`rules ${scope.scenarioId}`, draftOf(spec, interview));
  const draftStored = useDraftStored<Draft>(`rules ${scope.scenarioId}`);
  const [saved, setSaved] = useState<{ version: number; digest: string; changes: string[] }>();
  const action = useAction();
  const stale = dirty && stored.base !== spec.canonical_digest;
  const moved = dirty && !stale && stored.interview?.facts !== interview?.facts;
  const draft = dirty ? stored : draftOf(spec, interview);
  const edits = editsOf(spec, draft);
  const changed = dirty && JSON.stringify(inputIn(draft)) !== JSON.stringify(inputOf(spec));
  const numbers = [draft.latency, draft.volume].every((value) => /^\d*$/.test(value.trim()));

  function keep() {
    // The interview stays the one the person saw: newer answers are a decision of their own.
    const now = draftOf(spec, stored.interview);
    const { value, carried } = carryOver(stored.from, inputIn(stored), now.from, {
      tell: told,
      earlier: stored.carried,
    });
    setDraft({ ...now, ...value, carried });
  }

  function save() {
    action.run(async () => {
      const current = await latestBase(scope);
      if (current.digest !== draft.base) {
        onSaved();
        return {
          blocked:
            "Not saved: the specification changed elsewhere since you started. Your input is kept above. The current version is listed under Versions.",
        };
      }
      if (current.interview?.facts !== draft.interview?.facts) {
        onSaved();
        return {
          blocked:
            "Not saved: the interview changed since you started. Your input is kept. Decide above whether to take in the newer answers.",
        };
      }
      const { record } = await orReload(onSaved, () =>
        scope.client.call(
          "store_specification",
          {
            workspace_id: scope.workspace,
            scenario_id: scope.scenarioId,
            scenario_slug: spec.scenario_slug,
            expected_version: draft.version,
            discovery_version: current.interview?.version ?? null,
            edits: edits as Record<string, Schemas["JsonValue"]>,
          },
          { workspace: scope.workspace },
        ),
      );
      const before = draftOf(spec, interview).rules;
      setSaved({
        version: record.version,
        digest: record.canonical_digest,
        changes: record.business_rules
          .filter((rule) => before[rule.rule_id] !== rule.statement)
          .map((rule) => `${rule.rule_id}: "${before[rule.rule_id] ?? "new"}" became "${rule.statement}"`),
      });
      draftStored(stored);
      onSaved();
      return `Saved as specification version ${record.version}.`;
    });
  }

  return (
    <div>
      <h2>Change a rule</h2>
      <p>
        You are editing specification version {spec.version} <Digest value={spec.canonical_digest} />.{" "}
        <OpenRecord scenarioId={scope.scenarioId} target={spec.discovery_record_ref} name="Open the interview it came from" />
      </p>
      <NewerInterview from={spec.discovery_record_ref} written={sources.discovery} current={interview} />
      <h3>Business rules</h3>
      {spec.business_rules.map((rule) => (
        <div key={rule.rule_id}>
          <TextArea
            label={`Rule ${rule.rule_id}`}
            value={draft.rules[rule.rule_id] ?? rule.statement}
            onChange={(statement) => setDraft({ ...draft, rules: { ...draft.rules, [rule.rule_id]: statement } })}
          />
          <Origin statement={sourceOf(sources, "business_rules", rule.rule_id)} discovery={sources.discovery} />
        </div>
      ))}
      <h3>Decisions</h3>
      {spec.decision_points.map((item) => (
        <p key={item.decision_id}>
          <Checkbox
            checked={draft.decisions[item.decision_id] ?? item.requires_human_approval}
            onChange={(required) =>
              setDraft({ ...draft, decisions: { ...draft.decisions, [item.decision_id]: required } })
            }
          >
            {" "}
            A person must approve: {item.description}
          </Checkbox>{" "}
          <OriginMark statement={sourceOf(sources, "decision_points", item.decision_id)} />
        </p>
      ))}
      <h3>
        Targets <Provenance spec={spec} field="non_functional" />
      </h3>
      <TextField
        label="Slowest acceptable response time (ms)"
        inputMode="numeric"
        value={draft.latency}
        onChange={(latency) => setDraft({ ...draft, latency })}
      />
      <TextField
        label="Cases per day"
        inputMode="numeric"
        value={draft.volume}
        onChange={(volume) => setDraft({ ...draft, volume })}
      />
      <Preview door={scope} scenarioId={scope.scenarioId} slug={spec.scenario_slug} edits={edits} />
      <p>
        A saved version is final: it cannot be changed or taken back. You can always save a further version. An earlier
        approval does not cover it.
      </p>
      <KnownFailures door={scope} scenarioId={scope.scenarioId} slug={spec.scenario_slug} edits={editsOf(spec, draftOf(spec, interview))} />
      {dirty ? <p className="muted">Not saved. Kept while you are signed in; reloading the page loses it.</p> : null}
      {stale ? (
        <>
          <Banner tone="danger">
            The specification has a newer version than the one you started from. Saving is blocked.
          </Banner>
          <Button onClick={keep}>Keep my input and use the newer version</Button>
          <Button onClick={discard}>Discard my input and show the current version</Button>
        </>
      ) : (
        <CarriedOver carried={draft.carried} />
      )}
      {moved ? (
        <>
          <Banner tone="danger">
            The interview changed after you started. Preview before you decide: the preview holds the newer answers.{" "}
            {EDITED_PARTS_STAY}
          </Banner>
          <Button onClick={() => setDraft({ ...stored, interview })}>Keep my input and take in the newer answers</Button>
        </>
      ) : null}
      <Button
        authority="L1"
        disabledReason={
          stale || moved
            ? stale
              ? "Your input belongs to an older version."
              : "Decide first about the newer interview answers."
            : !changed
              ? "Nothing is changed."
              : numbers
                ? undefined
                : "Targets must be whole numbers."
        }
        onClick={save}
      >
        Save as a new version
      </Button>
      <ActionFeedback action={action} />
      {saved ? (
        <div>
          <p>
            New version {saved.version}, digest <code>{saved.digest}</code>. The earlier approval does not cover it: a new
            blueprint and a new approval are needed.
          </p>
          <ul>
            {saved.changes.map((change) => (
              <li key={change}>{change}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}
