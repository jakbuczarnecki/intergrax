// SCR-02 Describe: open a scenario from the problem statement, then add synthetic documents.

import { useCallback, useState, type FormEvent } from "react";
import { Link, useLocation, useNavigate } from "react-router";
import { Disclosure } from "../../components/Disclosure";
import { SelectField } from "../../components/SelectField";
import { TextArea } from "../../components/TextArea";
import { TextField } from "../../components/TextField";
import { useSession } from "../../auth/session";
import { Button } from "../../components/Button";
import { stepPath } from "../../shell/steps";
import { useDraft } from "../shared/drafts";
import { ActionFeedback, NeedsWorkspace, Load, VersionLine } from "../shared/parts";
import { useAction, useLatest } from "../shared/hooks";
import { readLatest } from "../shared/reads";
import { useScenario } from "../shared/scenario";
import type { Problem } from "../shared/types";
import { Uploads } from "./Uploads";

const CLASSIFICATIONS = ["PUBLIC", "INTERNAL", "CONFIDENTIAL", "RESTRICTED"] as const;

const EXAMPLES = [
  "Supplier invoices arrive by e-mail. Each must be matched with its order and delivery note; differences go to a person.",
  "Customer complaints arrive as text. Each must be sorted by topic and answered with a draft that a person approves.",
];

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
      return "The scenario was opened.";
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
        <strong>Use no real customer data.</strong> This is a sandbox: describe the problem with invented names and
        figures.
      </p>
      <Disclosure summary="Example descriptions">
        <ul>
          {EXAMPLES.map((example) => (
            <li key={example}>{example}</li>
          ))}
        </ul>
      </Disclosure>
      {fixedId ? null : text("scenarioId", "Scenario ID", "A short name without spaces or colons.")}
      {area("problem", "The business problem", "In your own words.")}
      {text("objective", "What should be achieved")}
      {area("goals", "Measurable goals (optional)", "One per line. The interview asks how each is measured.")}
      {area("constraints", "Constraints (optional)", "One per line.")}
      {text("domain", "Business area", "For example: finance.")}
      {text("language", "Language of the description")}
      <SelectField
        label="Data classification"
        value={draft.classification}
        disabled={action.busy}
        options={CLASSIFICATIONS.map((item) => [item, item.toLowerCase()] as const)}
        onChange={(chosen) => set({ classification: chosen as typeof draft.classification })}
      />
      {text("workItemId", "Work item ID", "The platform record that the scenario belongs to. Without spaces.")}
      {dirty ? (
        <p className="muted">
          Not saved yet. It stays while you move between screens; reloading the page or signing out loses it.
        </p>
      ) : null}
      <Button
        type="submit"
        disabledReason={
          !workspace
            ? "Sign in with a workspace ID."
            : complete
              ? undefined
              : "Fill the ID, problem, objective, business area and work item ID."
        }
      >
        Open the scenario
      </Button>
      <ActionFeedback banner action={action} />
    </form>
  );
}

export function NewScenario() {
  return (
    <section className="panel">
      <h1>New scenario</h1>
      <OpenScenarioForm />
    </section>
  );
}

export function Describe() {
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
      <h1>Describe</h1>
      {!door.workspace ? (
        <NeedsWorkspace />
      ) : (
        <Load retry={false} state={scenario} label="the scenario">
          {({ summary }) =>
            summary ? (
              <>
                {opened ? <p role="status">The scenario was opened.</p> : null}
                <Load retry={false} state={problem} label="the description">
                  {(record) =>
                    record ? (
                      <>
                        <h2>The problem as recorded</h2>
                        <p className="user-text">{record.problem_text_untrusted}</p>
                        <h2>Objective</h2>
                        <p className="user-text">{record.business_objective}</p>
                        <VersionLine name="Description" record={record} />
                      </>
                    ) : (
                      <p>The scenario has no recorded description.</p>
                    )
                  }
                </Load>
                <Uploads onStored={reload} />
                <p>
                  <Link to={stepPath(scenarioId, "discover")}>Go to the interview</Link>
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
