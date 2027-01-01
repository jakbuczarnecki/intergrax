// SCR-10: the test plan, one sandbox run (technical) and the evaluation record (business), never mixed.

import { useState } from "react";
import { SelectField } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import { Banner, GeneratedNotCertifiedBanner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { EmptyState } from "../../components/states";
import { Table } from "../../components/Table";
import { idPart, latestOfKind, listArtifacts, ofKind, type Scope } from "../shared/api";
import { useDraft } from "../shared/drafts";
import { SfxError } from "../../api/errors";
import { Evaluate } from "./Evaluate";
import { Iteration } from "./Iteration";
import { PlanTests } from "./PlanTests";
import { handlingWords } from "../shared/rules";
import { words } from "../shared/words";
import { useAction, useLoad, useScope } from "../shared/hooks";
import { ActionFeedback, Load, ScreenFrame, Tech } from "../shared/parts";
import { ForRun, listRuns, type OfRun, RunChooser, useRunIds } from "../shared/runIds";
import { readRun } from "../shared/runReport";
import { StartedRun, RunResult, RuleChecks, BusinessVerdict, type Plan, type Run, type Verdict } from "./RunResult";

async function readTests(scope: Scope) {
  const artifacts = await listArtifacts(scope);
  const [plan] = await latestOfKind<Plan>(scope, artifacts, "test-plan");
  const { record: started } = await scope.client.call(
    "list_sandbox_runs",
    { workspace_id: scope.workspace, scenario_id: scope.scenarioId, after_id: null, limit: 1 },
    { workspace: scope.workspace },
  );
  return {
    plan,
    unfinished: started.unfinished,
    runs: ofKind(artifacts, "sandbox-run").length,
    jobs: ofKind(artifacts, "engineering-job").map((item) => idPart(item.artifact_id)),
  };
}

const runBody = (scope: Scope, plan: Plan, jobId: string, runId: string) => ({
  workspace_id: scope.workspace,
  scenario_id: scope.scenarioId,
  job_id: jobId,
  run_id: runId.trim(),
  test_plan_ref: {
    schema_id: plan.schema_version,
    artifact_id: plan.artifact_id,
    version: plan.version,
    canonical_digest: plan.canonical_digest,
  },
});

const freshRunId = () => `run-${new Date().toISOString().slice(0, 19).replace(/[^0-9]/g, "")}`;

export function Test({ scenarioId }: { scenarioId: string }) {
  const scope = useScope(scenarioId);
  const tests = useLoad(`tests ${scope.workspace} ${scenarioId}`, () => readTests(scope));
  const { ids, setIds, missing } = useRunIds(scenarioId);
  const [job, setJob] = useState("");
  const [shown, setShown] = useState<{ run: Run; outputsOmitted: boolean }>();
  const [verdict, setVerdict] = useState<OfRun<Verdict>>();
  const [turn, setTurn] = useState(0);
  const [newRunId, setNewRunId, forgetNewRunId] = useDraft(`new run ${scenarioId}`, freshRunId(), { unsaved: false });
  const runAction = useAction();
  const verdictAction = useAction();
  const options = { workspace: scope.workspace };

  return (
    <ScreenFrame title="Sandbox tests" scenarioId={scenarioId} stateKey={turn}>
      <GeneratedNotCertifiedBanner />
      <Load state={tests} label="the test plan">
        {({ plan, runs, jobs, unfinished }) => {
          const chosen = job || jobs.at(-1) || "";
          const started = unfinished?.find((item) => item.job_ids.includes(chosen));
          return (
            <>
              <Banner tone="warning">
                {runs === 0 && !shown ? "Not tested yet." : "Sandbox runs are recorded. A recorded run is not a certification."}
              </Banner>
              {plan ? (
                <Table
                  caption={`Test plan version ${plan.version}: ${plan.test_cases.length} cases`}
                  rows={plan.test_cases}
                  rowKey={(row) => row.test_id}
                  emptyText="The plan has no case."
                  columns={[
                    { header: "Case", cell: (row) => row.description },
                    { header: "Kind", cell: (row) => words(row.kind) },
                    { header: "Expected", cell: (row) => row.expected_outcome },
                    { header: "Decided by", cell: (row) => handlingWords(row.expected_handling) },
                    { header: "Code", cell: (row) => <code>{row.test_id}</code> },
                  ]}
                />
              ) : (
                <EmptyState title="No test plan yet">
                  <p>Make the test plan below after the design is approved.</p>
                </EmptyState>
              )}
              <PlanTests scope={scope} onPlanned={tests.reload} />
              <h2>Run the sandbox tests</h2>
              <SelectField label="Build job" value={chosen} options={jobs.map((id) => [id, id] as const)} onChange={setJob} />
              {started ? <StartedRun run={started} onReload={tests.reload} /> : null}
              {unfinished === null ? (
                <Banner tone="warning">Studio cannot tell whether a run of this package is in progress.</Banner>
              ) : null}
              <Button
                authority="L2"
                disabledReason={
                  started?.state === "IN_PROGRESS"
                    ? "A run of this package is in progress."
                    : !plan
                      ? "There is no test plan."
                      : !chosen
                        ? "There is no build job."
                        : newRunId.trim()
                          ? undefined
                          : "The new run needs an ID; see the technical details."
                }
                onClick={() =>
                  runAction.run(async () => {
                    // Kept before the send: a retry after a lost answer names the same run.
                    setNewRunId(newRunId);
                    // Read again after a refusal too: another door may have started the run.
                    let record: Run;
                    let recorded = false;
                    let outputsOmitted = false;
                    try {
                      ({ record } = await scope.client
                        .call("run_sandbox", runBody(scope, plan as Plan, chosen, newRunId), options)
                        .finally(tests.reload));
                    } catch (error) {
                      if (!(error instanceof SfxError) || error.code !== "sfx.execution.run_recorded") {
                        throw error;
                      }
                      // The answer of an earlier send was lost: show what that send recorded.
                      const found = (await listRuns(scope)).find(
                        (item) => item.run_id === newRunId.trim() && item.job_ids.includes(chosen),
                      );
                      if (!found) {
                        throw error;
                      }
                      ({ run: record, outputsOmitted } = await readRun(scope, found.evidence_ref));
                      recorded = true;
                    }
                    setShown({ run: record, outputsOmitted });
                    setVerdict(undefined);
                    setIds({ missionId: "", candidateId: "", runId: record.run_id, blueprintVersion: null });
                    forgetNewRunId();
                    setTurn((value) => value + 1);
                    if (recorded) {
                      return "This run was already recorded. Its result is shown below.";
                    }
                    return "Sandbox run recorded. Read its results below.";
                  })
                }
              >
                Run sandbox tests
              </Button>
              {plan ? (
                <p className="muted">
                  The {plan.test_cases.length} cases run one after another, each in its own process. This can take many
                  minutes; the result appears here at the end. The run goes on if you leave this page; when you come back,
                  this page says since when it runs. When it has ended, it is listed under Results of a recorded run.
                </p>
              ) : null}
              <Tech>
                <TextField
                  label="ID of the new run"
                  hint="Studio proposes one. After a failed attempt keep it, so the service knows it is the same run."
                  type="text"
                  value={newRunId}
                  onChange={setNewRunId}
                />
              </Tech>
              <ActionFeedback action={runAction} />
              {shown ? <RunResult scope={scope} {...shown} /> : null}
              <Iteration
                scope={scope}
                jobs={jobs}
                turn={turn}
                onRecorded={(missionId, candidateId) => {
                  setIds({ ...ids, missionId, candidateId });
                  setTurn((value) => value + 1);
                }}
              />
              <h2>Results of a recorded run</h2>
              <RunChooser
                scenarioId={scenarioId}
                ids={ids}
                turn={turn}
                onChange={setIds}
              />
              {ids.runId.trim() ? <RuleChecks scope={scope} runId={ids.runId.trim()} /> : null}
              <h2>Business result (evaluation record)</h2>
              <Evaluate
                scope={scope}
                ids={ids}
                missing={missing}
                job={chosen}
                onEvaluated={(found) => {
                  setVerdict(found);
                  setTurn((value) => value + 1);
                }}
              />
              <Button
                disabledReason={missing}
                onClick={() =>
                  verdictAction.run(async () => {
                    setVerdict(undefined);
                    const { record } = await scope.client.call(
                      "show_verdict",
                      {
                        workspace_id: scope.workspace,
                        scenario_id: scenarioId,
                        mission_id: ids.missionId.trim(),
                        candidate_id: ids.candidateId.trim(),
                        run_id: ids.runId.trim(),
                      },
                      options,
                    );
                    setVerdict({ ids, record });
                    return "Evaluation record read.";
                  })
                }
              >
                Read the business result
              </Button>
              <ActionFeedback action={verdictAction} />
              <ForRun
                held={verdict}
                ids={ids}
                what="business result"
                none={<p className="muted">No business result is loaded, so nothing here counts as a success.</p>}
              >
                {(found) => <BusinessVerdict scope={scope} runId={ids.runId.trim()} verdict={found} />}
              </ForRun>
            </>
          );
        }}
      </Load>
    </ScreenFrame>
  );
}
