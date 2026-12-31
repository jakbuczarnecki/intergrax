// The test plan of an approved design: a person states the cases, the service composes and records the plan.
import { Link } from "react-router";
import { Button } from "../../components/Button";
import { Field } from "../../components/Field";
import { stepPath } from "../../shell/steps";
import { useDraft } from "../common-c/drafts";
import { readApprovedDesign, readCaller, type ApprovedDesign } from "../shared/authoring";
import type { Schemas, Scope } from "../shared/api";
import { useAction, useLoad } from "../shared/hooks";
import { ActionFeedback, Load, Tech } from "../shared/parts";

type Kind = Schemas["TruthCase"]["kind"];

interface CaseEntry {
  kind: Kind | "";
  description: string;
  outcome: string;
  fixture: string;
}

interface Entry {
  main: CaseEntry;
  refused: CaseEntry;
}

const EMPTY: CaseEntry = { kind: "", description: "", outcome: "", fixture: "" };
const BLANK: Entry = { main: EMPTY, refused: EMPTY };

const MAIN_KINDS = [
  ["POSITIVE", "A normal case that must succeed"],
  ["NEGATIVE", "A case that must be refused or handled as wrong"],
  ["SECURITY", "An attempt to misuse the system"],
  ["EVAL", "A case judged by an evaluation"],
] as const;
const REFUSED_KINDS = MAIN_KINDS.filter(([kind]) => kind === "NEGATIVE" || kind === "SECURITY");

const touched = (entry: CaseEntry) => Boolean(entry.kind || entry.description.trim() || entry.outcome.trim());
const filled = (entry: CaseEntry) => Boolean(entry.kind && entry.description.trim() && entry.outcome.trim());

const truthCase = (caseId: string, entry: CaseEntry): Schemas["TruthCase"] =>
  ({
    case_id: caseId,
    kind: entry.kind as Kind,
    description: entry.description.trim(),
    fixture_ref: entry.fixture.trim() || null,
    expected_outcome: entry.outcome.trim(),
  }) as Schemas["TruthCase"];

function CaseFields({
  title,
  entry,
  kinds,
  onChange,
}: {
  title: string;
  entry: CaseEntry;
  kinds: readonly (readonly [string, string])[];
  onChange: (entry: CaseEntry) => void;
}) {
  return (
    <>
      <Field label={`${title}: kind of case`}>
        {(control) => (
          <select {...control} value={entry.kind} onChange={(event) => onChange({ ...entry, kind: event.target.value as Kind | "" })}>
            <option value="">Choose</option>
            {kinds.map(([kind, text]) => (
              <option key={kind} value={kind}>
                {text}
              </option>
            ))}
          </select>
        )}
      </Field>
      {(
        [
          ["description", "what happens"],
          ["outcome", "what must come out"],
          ["fixture", "released input it uses (optional)"],
        ] as const
      ).map(([key, text]) => (
        <Field key={key} label={`${title}: ${text}`}>
          {(control) => (
            <input {...control} type="text" value={entry[key]} onChange={(event) => onChange({ ...entry, [key]: event.target.value })} />
          )}
        </Field>
      ))}
    </>
  );
}

function Form({ scope, design, onPlanned }: { scope: Scope; design: ApprovedDesign; onPlanned: () => void }) {
  const [entries, setEntries, forget] = useDraft<Record<string, Entry>>(`test plan ${scope.scenarioId}`, {});
  const action = useAction();
  const { blueprint, specification, approval, nextPlanVersion } = design;
  const criteria = specification.acceptance_criteria;
  const entry = (id: string) => entries[id] ?? BLANK;
  const incomplete = criteria.some((item) => {
    const { main, refused } = entry(item.criterion_id);
    return !filled(main) || (touched(refused) && !filled(refused));
  });

  const refusable = criteria.some((item) => {
    const { main, refused } = entry(item.criterion_id);
    return filled(refused) || main.kind === "NEGATIVE" || main.kind === "SECURITY";
  });

  return (
    <section aria-label="Make the test plan">
      <h2>Make the test plan</h2>
      <p>
        You say for each success check which cases prove it. The plan needs at least one case that must be refused. It is
        recorded in your name; nothing runs yet.
      </p>
      {criteria.map((item) => (
        <fieldset key={item.criterion_id}>
          <legend className="user-text">{item.statement}</legend>
          <CaseFields
            title="Main case"
            entry={entry(item.criterion_id).main}
            kinds={MAIN_KINDS}
            onChange={(main) => setEntries({ ...entries, [item.criterion_id]: { ...entry(item.criterion_id), main } })}
          />
          <details>
            <summary>Add a case that must be refused (optional)</summary>
            <CaseFields
              title="Refused case"
              entry={entry(item.criterion_id).refused}
              kinds={REFUSED_KINDS}
              onChange={(refused) => setEntries({ ...entries, [item.criterion_id]: { ...entry(item.criterion_id), refused } })}
            />
          </details>
          <Tech>
            <p>
              Criterion <code>{item.criterion_id}</code>
            </p>
          </Tech>
        </fieldset>
      ))}
      <Button
        authority="L1"
        disabledReason={
          criteria.length === 0
            ? "The summary has no success check."
            : incomplete
              ? "Fill the main case of every success check."
              : !refusable
                ? "Add at least one case that must be refused."
                : undefined
        }
        onClick={() =>
          action.run(async () => {
            await scope.client.call(
              "plan_tests",
              {
                workspace_id: scope.workspace,
                approval_ref: (approval as Schemas["ApprovalSummary"]).binding_id,
                planning: {
                  specification,
                  blueprint,
                  acceptance_truth: {
                    specification_ref: blueprint.specification_ref,
                    criteria: criteria.map((item) => {
                      const { main, refused } = entry(item.criterion_id);
                      return {
                        criterion_id: item.criterion_id,
                        oracle: truthCase("main", main),
                        adversarial_cases: filled(refused) ? [truthCase("refused", refused)] : [],
                      };
                    }),
                    eval_suites: [],
                  },
                  created_at: new Date().toISOString(),
                  created_by: await readCaller(scope, specification),
                  version: nextPlanVersion,
                },
              } as never,
              { workspace: scope.workspace },
            );
            forget();
            onPlanned();
            return "The test plan is recorded.";
          })
        }
      >
        Make the test plan
      </Button>
      <ActionFeedback action={action} />
    </section>
  );
}

/** Offered when the newest design has no test plan of its own. */
export function PlanTests({ scope, onPlanned }: { scope: Scope; onPlanned: () => void }) {
  const design = useLoad(`plan design ${scope.workspace} ${scope.scenarioId}`, () => readApprovedDesign(scope));
  return (
    <Load state={design} label="the design">
      {(found) => {
        if (!found || !found.approval) {
          return (
            <p>
              The test plan is made after the design is approved.{" "}
              <Link to={stepPath(scope.scenarioId, "approve")}>Go to Approve</Link>
            </p>
          );
        }
        if (found.testPlan?.blueprint_ref.canonical_digest === found.blueprint.canonical_digest) {
          return null;
        }
        return (
          <Form
            scope={scope}
            design={found}
            onPlanned={() => {
              design.reload();
              onPlanned();
            }}
          />
        );
      }}
    </Load>
  );
}
