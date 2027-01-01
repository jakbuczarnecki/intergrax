// The acceptance cases of an approved design: a person states them once; the test plan and the mission get the same
// value. The service gives the locked cases to nobody, so the person saves them as a file.
import { Link } from "react-router";
import { Button } from "../../components/Button";
import { Field } from "../../components/Field";
import { stepPath } from "../../shell/steps";
import { useEffect, useRef, useState } from "react";
import { Dialog } from "../../components/Dialog";
import { listMissions } from "../shared/runIds";
import { useDraft, useDraftChange } from "../common-c/drafts";
import { readApprovedDesign, readCaller, type ApprovedDesign } from "../shared/authoring";
import type { Schemas, Scope } from "../shared/api";
import { useAction, useLoad, type Action } from "../shared/hooks";
import { ActionFeedback, Load, Tech } from "../shared/parts";

type Kind = Schemas["TruthCase"]["kind"];
type Truth = Schemas["AcceptanceTruth"];
type Mode = "MANUAL" | "ASSISTED" | "";

/** The cases this browser holds after they were sent, for the second request and for the evaluation. */
export const useStatedCases = (scenarioId: string) =>
  useDraft<Truth | null>(`acceptance cases ${scenarioId}`, null, { unsaved: false });

/** A file made in the browser; nothing is requested. */
export function saveCases(scenarioId: string, truth: Truth) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(truth, null, 2)], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = `${scenarioId}-acceptance-cases.json`;
  link.click();
  URL.revokeObjectURL(url);
}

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

const touched = (entry: CaseEntry) =>
  Boolean(entry.kind || entry.description.trim() || entry.outcome.trim() || entry.fixture.trim());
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

const nothingToLose = () => false;
const BEING_SENT = "The cases are being sent.";

interface FormProps {
  scope: Scope;
  design: ApprovedDesign;
  planned: boolean;
  locked: boolean;
  onSent: () => void;
}

function Form({ scope, design, planned, locked, onSent }: FormProps) {
  const [entries, setEntries] = useDraft<Record<string, Entry>>(`test plan ${scope.scenarioId}`, {});
  const [kept, keepStated] = useStatedCases(scope.scenarioId);
  const settle = useDraftChange<Record<string, Entry>>(`test plan ${scope.scenarioId}`, nothingToLose);
  const setStated = (truth: Truth) => {
    keepStated(truth);
    // The typed cases stay as a start for a later design, but they are stored now.
    settle((typed) => typed);
  };
  // Known to the screen also when the person left it and came back while the cases were on their way.
  const [sending, setSending, arrived] = useDraft(`sending cases ${scope.scenarioId}`, false, { unsaved: false });
  const [lastLock, setLastLock, forgetLastLock] = useDraft<{ missionId: string; content: string; truth: Truth } | null>(
    `new mission ${scope.scenarioId}`,
    null,
    { unsaved: false },
  );
  const [mode, setMode] = useState<Mode>("");
  const [asking, setAsking] = useState(false);
  const [confirmed, setConfirmed] = useState(false);
  const planAction = useAction();
  const lockAction = useAction();
  const elsewhere = sending && !planAction.busy && !lockAction.busy;
  const waited = useRef(false);
  const reload = useRef(onSent);
  useEffect(() => {
    reload.current = onSent;
  });
  useEffect(() => {
    if (waited.current && !sending) {
      reload.current();
    }
    waited.current = elsewhere;
  }, [elsewhere, sending]);
  const send = (action: Action, work: Parameters<Action["run"]>[0]) =>
    action.run(async () => {
      setSending(true);
      try {
        return await work();
      } finally {
        arrived();
      }
    });
  const { blueprint, specification, approval, nextPlanVersion } = design;
  const criteria = specification.acceptance_criteria;
  const entry = (id: string) => entries[id] ?? BLANK;
  // Cases sent once are the ones sent again: the plan and the mission must speak of the same.
  const stated =
    kept?.specification_ref.canonical_digest === blueprint.specification_ref.canonical_digest ? kept : null;
  const incomplete =
    !stated &&
    criteria.some((item) => {
      const { main, refused } = entry(item.criterion_id);
      return !filled(main) || (touched(refused) && !filled(refused));
    });
  const refusable =
    stated !== null ||
    criteria.some((item) => {
      const { main, refused } = entry(item.criterion_id);
      return filled(refused) || main.kind === "NEGATIVE" || main.kind === "SECURITY";
    });
  const notReady =
    criteria.length === 0
      ? "The summary has no success check."
      : incomplete
        ? "Fill the main case of every success check, and every refused case you started."
        : !refusable
          ? "Add at least one case that must be refused."
          : undefined;

  const truth = (): Truth =>
    stated ??
    ({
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
    } as unknown as Truth);

  function lock() {
    setAsking(false);
    send(lockAction, async () => {
      const sent = truth();
      const content = JSON.stringify([mode, sent]);
      const same = lastLock?.content === content;
      if (lastLock && !same && (await listMissions(scope)).some((item) => item.mission_id === lastLock.missionId)) {
        // Only the answer of the earlier send was lost: its cases are the locked ones, not the changed ones.
        setStated(lastLock.truth);
        forgetLastLock();
        onSent();
        return {
          blocked:
            "Your earlier attempt had already locked the mission, with the cases you sent then. The later changes were not sent. Save the file of the locked cases if you have not yet.",
        };
      }
      // Kept before the send: the same lock sent again names the same mission, and the service answers it again.
      const missionId = same ? lastLock.missionId : `mission-${Date.now()}`;
      setLastLock({ missionId, content, truth: sent });
      await scope.client.call(
        "store_mission",
        {
          workspace_id: scope.workspace,
          scenario_id: scope.scenarioId,
          mission_id: missionId,
          execution_mode: mode as "MANUAL" | "ASSISTED",
          acceptance_truth: sent,
        },
        { workspace: scope.workspace },
      );
      forgetLastLock();
      setStated(sent);
      onSent();
      return "The mission is locked. Save the file of the acceptance cases if you have not yet.";
    });
  }

  return (
    <section aria-label="Acceptance cases">
      <h2>Acceptance cases</h2>
      <p>
        You say for each success check which cases prove it. The test plan and the mission get the same cases. At least
        one case must be refused.
      </p>
      {stated ? (
        <p>You already sent the cases; the same ones are sent again.</p>
      ) : (
        criteria.map((item) => (
          // What is typed while the cases are being sent would not be in them.
          <fieldset key={item.criterion_id} disabled={planAction.busy || lockAction.busy || sending}>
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
                onChange={(refused) =>
                  setEntries({ ...entries, [item.criterion_id]: { ...entry(item.criterion_id), refused } })
                }
              />
            </details>
            <Tech>
              <p>
                Criterion <code>{item.criterion_id}</code>
              </p>
            </Tech>
          </fieldset>
        ))
      )}
      {elsewhere ? <p role="status">These cases are being sent. They open again if the service refuses them.</p> : null}
      {planned ? null : (
        <>
          <h3>Make the test plan</h3>
          <p>It is recorded in your name; nothing runs yet.</p>
          <Button
            authority="L1"
            disabledReason={elsewhere ? BEING_SENT : notReady}
            onClick={() =>
              send(planAction, async () => {
                const sent = truth();
                await scope.client.call(
                  "plan_tests",
                  {
                    workspace_id: scope.workspace,
                    approval_ref: (approval as Schemas["ApprovalSummary"]).binding_id,
                    planning: {
                      specification,
                      blueprint,
                      acceptance_truth: sent,
                      created_at: new Date().toISOString(),
                      created_by: await readCaller(scope, specification),
                      version: nextPlanVersion,
                    },
                  } as never,
                  { workspace: scope.workspace },
                );
                setStated(sent);
                onSent();
                return "The test plan is recorded.";
              })
            }
          >
            Make the test plan
          </Button>
          <ActionFeedback action={planAction} />
        </>
      )}
      <h3>Lock the mission</h3>
      {locked ? (
        <p>The mission is locked: its goal and acceptance cases cannot be changed.</p>
      ) : (
        <p>
          Locking records the goal and these cases for the evaluation. They cannot be changed afterwards. It is recorded in
          your name.
        </p>
      )}
      <p>
        The evaluation needs the file of the cases. Studio and the service give the locked cases to nobody and Studio
        cannot restore the file.
      </p>
      {notReady ? null : (
        <Button onClick={() => saveCases(scope.scenarioId, truth())}>Save the acceptance cases as a file</Button>
      )}
      {locked ? null : (
        <>
          <Field label="How the work is led">
            {(control) => (
              <select {...control} value={mode} onChange={(event) => setMode(event.target.value as Mode)}>
                <option value="">Choose</option>
                <option value="MANUAL">A person does each step</option>
                <option value="ASSISTED">A person leads, an assistant helps</option>
              </select>
            )}
          </Field>
          <Button
            authority="L2"
            disabledReason={
              elsewhere
                ? BEING_SENT
                : notReady
                  ? "State the cases above first."
                  : mode
                    ? undefined
                    : "Choose how the work is led."
            }
            onClick={() => {
              setConfirmed(false);
              setAsking(true);
            }}
          >
            Lock the mission
          </Button>
        </>
      )}
      <Dialog open={asking} title="Lock the goal and the acceptance cases" onClose={() => setAsking(false)}>
        <p>The goal and the acceptance cases cannot be changed afterwards. Save the file of the cases first.</p>
        <label>
          <input type="checkbox" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} /> I reviewed these
          cases and I lock them
        </label>
        <p>
          <Button disabledReason={confirmed ? undefined : "Tick the confirmation first."} onClick={lock}>
            Lock goal and cases
          </Button>
        </p>
      </Dialog>
      <ActionFeedback action={lockAction} />
    </section>
  );
}

/** The mission a person leads towards the goal of this design. */
export const humanLed = (item: Schemas["MissionSummary"]) =>
  item.goal_digest !== null && item.execution_mode !== "BOUNDED_AUTONOMOUS";

/** Offered until the newest design has its test plan and its goal a mission; afterwards only the file remains. */
export function PlanTests({ scope, onPlanned }: { scope: Scope; onPlanned: () => void }) {
  const design = useLoad(`plan design ${scope.workspace} ${scope.scenarioId}`, async () => {
    const found = await readApprovedDesign(scope);
    return found && { ...found, missions: await listMissions(scope) };
  });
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
        return (
          <Form
            scope={scope}
            design={found}
            planned={found.testPlan?.blueprint_ref.canonical_digest === found.blueprint.canonical_digest}
            locked={found.missions.some(
              (item) => humanLed(item) && item.goal_digest === found.blueprint.specification_ref.canonical_digest,
            )}
            onSent={() => {
              design.reload();
              onPlanned();
            }}
          />
        );
      }}
    </Load>
  );
}
