// The evaluation of a recorded run against the locked acceptance cases. The service gives them to nobody: they come
// from this browser or from the file saved when the mission was locked. The service judges whether they are the ones.
import { useState } from "react";
import { FileField } from "../../components/FileField";
import { SfxError } from "../../api/errors";
import { Button } from "../../components/Button";
import type { Schemas, Scope } from "../shared/api";
import { useAction } from "../shared/hooks";
import { ActionFeedback } from "../shared/parts";
import { listRuns, type OfRun, type RunIds } from "../shared/runIds";
import { useStatedCases } from "./statedCases";
import { testMissionTexts } from "../../language/catalog/screens/testMission";
import { useLanguage } from "../../language/context";
import type { Language } from "../../language/language";

type Truth = Schemas["AcceptanceTruth"];

export const FILE_LIMIT = 256 * 1024;

/** Only the shape is looked at here; the service judges the content. */
export async function readCases(file: File, language: Language = "en"): Promise<Truth | string> {
  const t = testMissionTexts[language];
  if (file.size > FILE_LIMIT) {
    return t.tooLarge;
  }
  let found: unknown;
  try {
    found = JSON.parse(await file.text());
  } catch {
    return t.notCases;
  }
  const truth = found as Partial<Truth> | null;
  return truth && typeof truth === "object" && truth.specification_ref && Array.isArray(truth.criteria)
    ? (truth as Truth)
    : t.notCases;
}

export function Evaluate({
  scope,
  ids,
  missing,
  job,
  onEvaluated,
}: {
  scope: Scope;
  ids: RunIds;
  missing: string | undefined;
  /** The job to name when the run names none. */
  job: string;
  onEvaluated: (verdict: OfRun<Schemas["ScenarioEvaluationVerdict"]>) => void;
}) {
  const { language } = useLanguage();
  const t = testMissionTexts[language];
  const [stated] = useStatedCases(scope.scenarioId);
  const [file, setFile] = useState<Truth | string>();
  const action = useAction();
  const truth = typeof file === "object" ? file : file === undefined ? stated : null;

  return (
    <section aria-label={t.evaluateRegion}>
      <p>{t.evaluateIntro}</p>
      <FileField
        label={t.casesFile}
        hint={stated ? t.fileNotNeeded : t.fileWasSaved}
        accept="application/json,.json"
        onFile={(chosen) => {
          if (!chosen) {
            setFile(undefined);
            return;
          }
          void readCases(chosen, language).then(setFile);
        }}
      />
      {typeof file === "string" ? <p role="alert">{file}</p> : null}
      <Button
        authority="L2"
        disabledReason={missing ?? (truth ? undefined : t.chooseFile)}
        onClick={() =>
          action.run(async () => {
            const run = (await listRuns(scope)).find((item) => item.run_id === ids.runId.trim());
            try {
              const { record } = await scope.client.call(
                "evaluate_run",
                {
                  workspace_id: scope.workspace,
                  scenario_id: scope.scenarioId,
                  job_id: run?.job_id ?? job,
                  run_id: ids.runId.trim(),
                  mission_id: ids.missionId.trim(),
                  candidate_id: ids.candidateId.trim(),
                  acceptance_truth: truth as Truth,
                },
                { workspace: scope.workspace },
              );
              onEvaluated({ ids, record });
            } catch (error) {
              if (error instanceof SfxError && error.code === "sfx.policy.acceptance_suite_mismatch") {
                return { blocked: t.wrongCases };
              }
              throw error;
            }
            return t.evaluated;
          })
        }
      >
        {t.evaluateAction}
      </Button>
      <ActionFeedback action={action} />
    </section>
  );
}
