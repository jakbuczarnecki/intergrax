// SCR-02 Describe: open a scenario from the problem statement, then add synthetic documents.

import { useCallback, useState, type FormEvent } from "react";
import { Link, useLocation, useNavigate } from "react-router";
import { Disclosure } from "../../components/Disclosure";
import { SelectField } from "../../components/SelectField";
import { TextArea } from "../../components/TextArea";
import { TextField } from "../../components/TextField";
import { useSession } from "../../auth/session";
import { Button } from "../../components/Button";
import { stepPath } from "../shared/steps";
import { useDraft } from "../shared/drafts";
import { ActionFeedback, NeedsWorkspace, Load, VersionLine } from "../shared/parts";
import { useAction, useLatest } from "../shared/hooks";
import { readLatest } from "../shared/reads";
import { useScenario } from "../shared/scenario";
import { CLASSIFICATIONS, useParts } from "../shared/summaryParts";
import type { Problem } from "../shared/types";
import { Uploads } from "./Uploads";
import { describeScreenTexts } from "../../language/catalog/screens/describe";
import { useTexts } from "../../language/context";

const EMPTY = {
  scenarioId: "",
  workItemId: "",
  problem: "",
  objective: "",
  domain: "",
  language: "en",
  classification: "INTERNAL" as (typeof CLASSIFICATIONS)[number],
  constraints: "",
  goals: "",
};

const lines = (text: string) =>
  text
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);

export function OpenScenarioForm({ fixedId, onOpened }: { fixedId?: string; onOpened?: () => void }) {
  const { client, workspace } = useSession();
  const navigate = useNavigate();
  const [draft, setDraft, clearDraft, dirty] = useDraft(`open:${fixedId ?? ""}`, EMPTY);
  const action = useAction();
  const t = useTexts(describeScreenTexts).describe;
  const scenarioId = fixedId ?? draft.scenarioId.trim();
  const set = (patch: Partial<typeof EMPTY>) => setDraft({ ...draft, ...patch });
  const complete = Boolean(
    scenarioId && draft.workItemId.trim() && draft.problem.trim() && draft.objective.trim() && draft.domain.trim(),
  );

  function submit(event: FormEvent) {
    event.preventDefault();
    if (!complete) {
      return;
    }
    action.run(async () => {
      await client.call(
        "open_scenario",
        {
          workspace_id: workspace,
          scenario_id: scenarioId,
          work_item_id: draft.workItemId.trim(),
          problem_text_untrusted: draft.problem,
          business_objective: draft.objective,
          domain: draft.domain,
          language: draft.language,
          data_classification: draft.classification,
          constraints: lines(draft.constraints),
          stakeholders: [],
          success_criteria: lines(draft.goals).map((statement, index) => ({
            criterion_id: `SC-${String(index + 1).padStart(3, "0")}`,
            statement,
          })),
        },
        { workspace },
      );
      clearDraft();
      onOpened?.();
      if (!fixedId) {
        // This form leaves the screen now, so the next one says that it worked.
        navigate(stepPath(scenarioId, "describe"), { state: { opened: true } });
      }
      return t.opened;
    });
  }

  // The description is stored once; text written while it is being stored would belong to nothing.
  const text = (name: keyof typeof EMPTY, label: string, hint?: string) => (
    <TextField
      label={label}
      hint={hint}
      type="text"
      value={draft[name]}
      readOnly={action.busy}
      onChange={(typed) => set({ [name]: typed })}
    />
  );
  const area = (name: keyof typeof EMPTY, label: string, hint: string) => (
    <TextArea
      label={label}
      hint={hint}
      rows={4}
      value={draft[name]}
      readOnly={action.busy}
      onChange={(typed) => set({ [name]: typed })}
    />
  );

  return (
    <form onSubmit={submit} noValidate>
      <p>
        <strong>{t.noRealData}</strong> {t.sandbox}
      </p>
      <Disclosure summary={t.examplesSummary}>
        <ul>
          {Object.values(t.examples).map((example) => (
            <li key={example}>{example}</li>
          ))}
        </ul>
      </Disclosure>
      {fixedId ? null : text("scenarioId", t.scenarioId, t.scenarioIdHint)}
      {area("problem", t.problem, t.ownWords)}
      {text("objective", t.objective)}
      {area("goals", t.goals, t.goalsHint)}
      {area("constraints", t.constraints, t.onePerLine)}
      {text("domain", t.domain, t.domainHint)}
      {text("language", t.language)}
      <SelectField
        label={t.classification}
        value={draft.classification}
        disabled={action.busy}
        options={CLASSIFICATIONS.map((item) => [item, t.classes[item]] as const)}
        onChange={(chosen) => set({ classification: chosen as typeof draft.classification })}
      />
      {text("workItemId", t.workItemId, t.workItemHint)}
      {dirty ? (
        <p className="muted">
          {t.unsaved}
        </p>
      ) : null}
      <Button
        type="submit"
        disabledReason={
          !workspace
            ? t.needsWorkspaceId
            : complete
              ? undefined
              : t.fillAll
        }
      >
        {t.open}
      </Button>
      <ActionFeedback banner action={action} />
    </form>
  );
}

export function NewScenario() {
  const t = useTexts(describeScreenTexts).describe;
  return (
    <section className="panel">
      <h1>{t.newTitle}</h1>
      <OpenScenarioForm />
    </section>
  );
}

export function Describe() {
  const t = useTexts(describeScreenTexts).describe;
  const { PART } = useParts();
  const scenario = useScenario();
  const { door, scenarioId, data, reload } = scenario;
  const location = useLocation();
  const [openedHere, setOpenedHere] = useState(false);
  const opened = openedHere || (location.state as { opened?: boolean } | null)?.opened === true;
  const artifacts = data?.artifacts;
  const load = useCallback(
    () => readLatest<Problem>(door, scenarioId, artifacts ?? [], "problem-statement"),
    [door, scenarioId, artifacts],
  );
  const problem = useLatest(artifacts ? load : undefined);

  return (
    <section className="panel">
      <h1>{t.title}</h1>
      {!door.workspace ? (
        <NeedsWorkspace />
      ) : (
        <Load retry={false} state={scenario} label={t.theScenario}>
          {({ summary }) =>
            summary ? (
              <>
                {opened ? <p role="status">{t.opened}</p> : null}
                <Load retry={false} state={problem} label={t.theDescription}>
                  {(record) =>
                    record ? (
                      <>
                        <h2>{t.recorded}</h2>
                        <p className="user-text">{record.problem_text_untrusted}</p>
                        <h2>{PART.objective}</h2>
                        <p className="user-text">{record.business_objective}</p>
                        <VersionLine name={t.recordName} record={record} />
                      </>
                    ) : (
                      <p>{t.noDescription}</p>
                    )
                  }
                </Load>
                <Uploads onStored={reload} />
                <p>
                  <Link to={stepPath(scenarioId, "discover")}>{t.toInterview}</Link>
                </p>
              </>
            ) : (
              <OpenScenarioForm
                fixedId={scenarioId}
                onOpened={() => {
                  setOpenedHere(true);
                  reload();
                }}
              />
            )
          }
        </Load>
      )}
    </section>
  );
}
