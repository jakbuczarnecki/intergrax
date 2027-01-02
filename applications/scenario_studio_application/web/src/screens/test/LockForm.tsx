import { useEffect, useRef, useState } from "react";
import { Checkbox } from "../../components/Checkbox";
import { Disclosure } from "../../components/Disclosure";
import { SelectField } from "../../components/SelectField";
import { Button } from "../../components/Button";
import { Dialog } from "../../components/Dialog";
import { listMissions } from "../shared/runIds";
import { useDraft, useDraftChange } from "../shared/drafts";
import { readCaller, type ApprovedDesign } from "../shared/authoring";
import type { Schemas, Scope } from "../shared/api";
import { useAction, type Action } from "../shared/hooks";
import { ActionFeedback, Tech } from "../shared/parts";
import {
  BLANK,
  MAIN_KINDS,
  REFUSED_KINDS,
  touched,
  filled,
  truthCase,
  CaseFields,
  type Truth,
  type Entry,
} from "./CaseFields";
import { useStatedCases, saveCases } from "./statedCases";
import { useParts } from "../shared/summaryParts";
import { useWords } from "../shared/words";
import { testMissionTexts } from "../../language/catalog/screens/testMission";
import { useTexts } from "../../language/context";

type Mode = "MANUAL" | "ASSISTED" | "";

const nothingToLose = () => false;

interface FormProps {
  scope: Scope;
  design: ApprovedDesign;
  planned: boolean;
  locked: boolean;
  onSent: () => void;
}

export function Form({ scope, design, planned, locked, onSent }: FormProps) {
  const t = useTexts(testMissionTexts);
  const { words, MODE_MEANS } = useWords();
  const { SUCCESS_CHECK } = useParts();
  const [entries, setEntries] = useDraft<Record<string, Entry>>(`test-plan ${scope.scenarioId}`, {});
  const [kept, keepStated] = useStatedCases(scope.scenarioId);
  const settle = useDraftChange<Record<string, Entry>>(`test-plan ${scope.scenarioId}`, nothingToLose);
  const setStated = (truth: Truth) => {
    keepStated(truth);
    // The typed cases stay as a start for a later design, but they are stored now.
    settle((typed) => typed);
  };
  // Known to the screen also when the person left it and came back while the cases were on their way.
  const [sending, setSending, arrived] = useDraft(`sending-cases ${scope.scenarioId}`, false, { unsaved: false });
  const [lastLock, setLastLock, forgetLastLock] = useDraft<{ missionId: string; content: string; truth: Truth } | null>(
    `new-mission ${scope.scenarioId}`,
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
      ? t.noCheck
      : incomplete
        ? t.incomplete
        : !refusable
          ? t.notRefusable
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
        return { blocked: t.alreadyLocked };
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
      return t.lockedNow;
    });
  }

  return (
    <section aria-label={t.casesHeading}>
      <h2>{t.casesHeading}</h2>
      <p>{t.casesIntro}</p>
      {stated ? (
        <p>{t.sentAlready}</p>
      ) : (
        criteria.map((item) => (
          // What is typed while the cases are being sent would not be in them.
          <fieldset key={item.criterion_id} disabled={planAction.busy || lockAction.busy || sending}>
            <legend className="user-text">{item.statement}</legend>
            <CaseFields
              title={t.mainCase}
              entry={entry(item.criterion_id).main}
              kinds={MAIN_KINDS}
              onChange={(main) => setEntries({ ...entries, [item.criterion_id]: { ...entry(item.criterion_id), main } })}
            />
            <Disclosure summary={t.addRefused}>
              <CaseFields
                title={t.refusedCase}
                entry={entry(item.criterion_id).refused}
                kinds={REFUSED_KINDS}
                onChange={(refused) =>
                  setEntries({ ...entries, [item.criterion_id]: { ...entry(item.criterion_id), refused } })
                }
              />
            </Disclosure>
            <Tech>
              <p>
                {SUCCESS_CHECK} <code>{item.criterion_id}</code>
              </p>
            </Tech>
          </fieldset>
        ))
      )}
      {elsewhere ? <p role="status">{t.elsewhere}</p> : null}
      {planned ? null : (
        <>
          <h3>{t.planHeading}</h3>
          <p>{t.planIntro}</p>
          <Button
            authority="L1"
            disabledReason={elsewhere ? t.beingSent : notReady}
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
                return t.planRecorded;
              })
            }
          >
            {t.planAction}
          </Button>
          <ActionFeedback action={planAction} />
        </>
      )}
      <h3>{t.lockHeading}</h3>
      {locked ? <p>{t.isLocked}</p> : <p>{t.lockExplains}</p>}
      <p>{t.fileNeeded}</p>
      {notReady ? null : <Button onClick={() => saveCases(scope.scenarioId, truth())}>{t.saveFile}</Button>}
      {locked ? null : (
        <>
          <SelectField
            label={t.howLed}
            value={mode}
            options={[
              ["", t.choose],
              ...(["MANUAL", "ASSISTED"] as const).map(
                (item) => [item, `${words(item)}: ${MODE_MEANS[item]}`] as const,
              ),
            ]}
            onChange={(chosen) => setMode(chosen as Mode)}
          />
          <Button
            authority="L2"
            disabledReason={
              elsewhere ? t.beingSent : notReady ? t.stateFirst : mode ? undefined : t.chooseHow
            }
            onClick={() => {
              setConfirmed(false);
              setAsking(true);
            }}
          >
            {t.lockAction}
          </Button>
        </>
      )}
      <Dialog open={asking} title={t.dialogTitle} onClose={() => setAsking(false)}>
        <p>{t.dialogText}</p>
        <Checkbox checked={confirmed} onChange={setConfirmed}>
          {" "}
          {t.reviewed}
        </Checkbox>
        <p>
          <Button disabledReason={confirmed ? undefined : t.tickFirst} onClick={lock}>
            {t.lockBoth}
          </Button>
        </p>
      </Dialog>
      <ActionFeedback action={lockAction} />
    </section>
  );
}
