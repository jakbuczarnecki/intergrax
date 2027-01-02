import { useState } from "react";
import { Checkbox } from "../../components/Checkbox";
import { TextArea } from "../../components/TextArea";
import { TextField } from "../../components/TextField";
import { Button } from "../../components/Button";
import { Digest } from "../../components/Digest";
import { type Schemas, type Scope } from "../shared/api";
import { carryOver } from "../shared/CarriedOver";
import { StaleInput } from "../shared/StaleInput";
import { statementTexts } from "../../language/catalog/statements";
import { useLanguage, useTexts } from "../../language/context";
import { improveScreenTexts } from "../../language/catalog/screens/improve";
import { useDraft, useDraftStored } from "../shared/drafts";
import { KnownFailures, Preview } from "../shared/Preview";
import { orReload } from "../shared/reads";
import {
  InterviewMoved,
  NewerInterview,
  OriginMark,
  Source,
  Origin,
  sourceOf,
  type InterviewState,
  type Sources,
} from "../shared/statements";
import { useParts } from "../shared/summaryParts";
import { useAction } from "../shared/hooks";
import { ActionFeedback } from "../shared/parts";
import { OpenRecord } from "../shared/record";
import { latestBase, type Spec } from "./reads";
import { draftOf, toldIn, inputIn, inputOf, editsOf, type Draft } from "./draft";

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
  const t = useTexts(improveScreenTexts);
  const statements = useTexts(statementTexts);
  const { language } = useLanguage();
  const { PART, TARGET } = useParts();
  const [stored, setDraft, discard, dirty] = useDraft<Draft>(
    `rules ${scope.scenarioId}`,
    draftOf(spec, interview, language),
  );
  const draftStored = useDraftStored<Draft>(`rules ${scope.scenarioId}`);
  const [saved, setSaved] = useState<{
    version: number;
    digest: string;
    changes: { id: string; before: string | undefined; after: string }[];
  }>();
  const action = useAction();
  const stale = dirty && stored.base !== spec.canonical_digest;
  const moved = dirty && !stale && stored.interview?.facts !== interview?.facts;
  const draft = dirty ? stored : draftOf(spec, interview, language);
  const edits = editsOf(spec, draft);
  const changed = dirty && JSON.stringify(inputIn(draft)) !== JSON.stringify(inputOf(spec));
  const numbers = [draft.latency, draft.volume].every((value) => /^\d*$/.test(value.trim()));

  function keep() {
    // The interview stays the one the person saw: newer answers are a decision of their own.
    const now = draftOf(spec, stored.interview, language);
    // Names worded in another language are not a renaming; a decision is named by what the person wrote.
    const names =
      stored.language === language
        ? stored.from.names
        : { ...now.from.names, decisions: stored.from.names.decisions ?? {} };
    const { value, carried } = carryOver({ ...stored.from, names }, inputIn(stored), now.from, {
      tell: toldIn(language),
      earlier: stored.carried,
      nothing: statements.nothing,
    });
    setDraft({ ...now, ...value, carried });
  }

  function save() {
    action.run(async () => {
      const current = await latestBase(scope);
      if (current.digest !== draft.base) {
        onSaved();
        return {
          blocked: t.changedElsewhere,
        };
      }
      if (current.interview?.facts !== draft.interview?.facts) {
        onSaved();
        return {
          blocked: t.interviewChanged,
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
      const before = inputOf(spec).rules;
      setSaved({
        version: record.version,
        digest: record.canonical_digest,
        changes: record.business_rules
          .filter((rule) => before[rule.rule_id] !== rule.statement)
          .map((rule) => ({ id: rule.rule_id, before: before[rule.rule_id], after: rule.statement })),
      });
      draftStored(stored);
      onSaved();
      return t.savedAs(record.version);
    });
  }

  return (
    <div>
      <h2>{t.changeRule}</h2>
      <p>
        {t.editing} {spec.version} <Digest value={spec.canonical_digest} />.{" "}
        <OpenRecord scenarioId={scope.scenarioId} target={spec.discovery_record_ref} name={t.openInterview} />
      </p>
      <NewerInterview from={spec.discovery_record_ref} written={sources.discovery} current={interview} />
      <h3>{PART.business_rules}</h3>
      {spec.business_rules.map((rule) => (
        <div key={rule.rule_id}>
          <TextArea
            label={t.rule(rule.rule_id)}
            value={draft.rules[rule.rule_id] ?? rule.statement}
            onChange={(statement) => setDraft({ ...draft, rules: { ...draft.rules, [rule.rule_id]: statement } })}
          />
          <Origin statement={sourceOf(sources, "business_rules", rule.rule_id)} discovery={sources.discovery} />
        </div>
      ))}
      <h3>{PART.decision_points}</h3>
      {spec.decision_points.map((item) => (
        <p key={item.decision_id}>
          <Checkbox
            checked={draft.decisions[item.decision_id] ?? item.requires_human_approval}
            onChange={(required) =>
              setDraft({ ...draft, decisions: { ...draft.decisions, [item.decision_id]: required } })
            }
          >
            {" "}
            {t.mustApprove(item.description)}
          </Checkbox>{" "}
          <OriginMark statement={sourceOf(sources, "decision_points", item.decision_id)} />
        </p>
      ))}
      <h3>
        {PART.non_functional} <Source source={spec.field_provenance["non_functional"]} />
      </h3>
      <TextField
        label={TARGET.latency_p95_target_ms}
        inputMode="numeric"
        value={draft.latency}
        onChange={(latency) => setDraft({ ...draft, latency })}
      />
      <TextField
        label={TARGET.volume_per_day}
        inputMode="numeric"
        value={draft.volume}
        onChange={(volume) => setDraft({ ...draft, volume })}
      />
      <Preview door={scope} scenarioId={scope.scenarioId} slug={spec.scenario_slug} edits={edits} />
      <p>
        {statements.savedIsFinal} {t.notCovered}
      </p>
      <KnownFailures door={scope} scenarioId={scope.scenarioId} slug={spec.scenario_slug} edits={editsOf(spec, draftOf(spec, interview, language))} />
      {dirty ? <p className="muted">{t.notSaved}</p> : null}
      <StaleInput
        stale={stale}
        onKeep={keep}
        discard={t.discard}
        onDiscard={discard}
        carried={draft.carried}
      >
        {t.newer}
      </StaleInput>
      {moved ? <InterviewMoved onKeep={() => setDraft({ ...stored, interview })} /> : null}
      <Button
        authority="L1"
        disabledReason={
          stale || moved
            ? stale
              ? statements.staleReason
              : statements.answersFirst
            : !changed
              ? t.unchanged
              : numbers
                ? undefined
                : t.wholeNumbers
        }
        onClick={save}
      >
        {t.save}
      </Button>
      <ActionFeedback action={action} />
      {saved ? (
        <div>
          <p>
            {t.newVersion(saved.version)} <code>{saved.digest}</code>. {t.newDesignNeeded}
          </p>
          <ul>
            {saved.changes.map((change) => (
              <li key={change.id}>{t.became(change.id, change.before, change.after)}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}
