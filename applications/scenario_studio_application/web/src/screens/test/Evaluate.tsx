// The evaluation of a recorded run against the locked acceptance cases. The service gives them to nobody: they come
// from this browser or from the file saved when the mission was locked. The service judges whether they are the ones.
import { useState } from "react";
import { SfxError } from "../../api/errors";
import { Button } from "../../components/Button";
import { Field } from "../../components/Field";
import type { Schemas, Scope } from "../shared/api";
import { useAction } from "../shared/hooks";
import { ActionFeedback } from "../shared/parts";
import { listRuns, type OfRun, type RunIds } from "../shared/runIds";
import { useStatedCases } from "./PlanTests";

type Truth = Schemas["AcceptanceTruth"];

export const FILE_LIMIT = 256 * 1024;
const NOT_CASES = "This file is not a saved acceptance cases document. Choose the file saved when the mission was locked.";

/** Only the shape is looked at here; the service judges the content. */
export async function readCases(file: File): Promise<Truth | string> {
  if (file.size > FILE_LIMIT) {
    return "This file is too large to be the acceptance cases (at most 256 KB).";
  }
  let found: unknown;
  try {
    found = JSON.parse(await file.text());
  } catch {
    return NOT_CASES;
  }
  const truth = found as Partial<Truth> | null;
  return truth && typeof truth === "object" && truth.specification_ref && Array.isArray(truth.criteria)
    ? (truth as Truth)
    : NOT_CASES;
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
  const [stated] = useStatedCases(scope.scenarioId);
  const [file, setFile] = useState<Truth | string>();
  const action = useAction();
  const truth = typeof file === "object" ? file : file === undefined ? stated : null;

  return (
    <section aria-label="Evaluate the run">
      <p>
        The evaluation compares the recorded run with the locked acceptance cases of the mission. It is recorded in your
        name.
      </p>
      <Field
        label="File of the acceptance cases"
        hint={stated ? "Not needed: the cases you sent are still in this browser." : "The file saved when the mission was locked."}
      >
        {(control) => (
          <input
            {...control}
            type="file"
            accept="application/json,.json"
            onChange={(event) => {
              const chosen = event.target.files?.[0];
              if (!chosen) {
                setFile(undefined);
                return;
              }
              void readCases(chosen).then(setFile);
            }}
          />
        )}
      </Field>
      {typeof file === "string" ? <p role="alert">{file}</p> : null}
      <Button
        authority="L2"
        disabledReason={missing ?? (truth ? undefined : "Choose the file of the acceptance cases.")}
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
                return {
                  blocked:
                    "These are not the acceptance cases this mission locked, so nothing was evaluated. Choose the file saved when it was locked.",
                };
              }
              throw error;
            }
            return "The run is evaluated.";
          })
        }
      >
        Evaluate this run
      </Button>
      <ActionFeedback action={action} />
    </section>
  );
}
