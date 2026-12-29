// SCR-10: the test plan, one sandbox run (technical) and the evaluation record (business), never mixed.
import { useState } from "react";
import { Banner, GeneratedNotCertifiedBanner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { Field } from "../../components/Field";
import { EmptyState } from "../../components/states";
import { StatusChip, type Tone } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import { idPart, latestOfKind, listArtifacts, ofKind, type Schemas, type Scope } from "../shared/api";
import { useAction, useLoad, useScope } from "../shared/hooks";
import { ActionFeedback, Load, NotAvailable, ScreenFrame, Tech } from "../shared/parts";
import { EvidenceLinks } from "../shared/record";
import { RunIdFields, useRunIds } from "../shared/runIds";
import { words } from "../shared/words";

type Plan = Schemas["ScenarioTestPlan"];
type Run = Schemas["SandboxRunResult"];
type Verdict = Schemas["ScenarioEvaluationVerdict"];

async function readTests(scope: Scope) {
  const artifacts = await listArtifacts(scope);
  const [plan] = await latestOfKind<Plan>(scope, artifacts, "test-plan");
  const [spec] = await latestOfKind<Schemas["BusinessScenarioSpecification"]>(scope, artifacts, "specification");
  return {
    plan,
    criteria: new Map(spec?.acceptance_criteria.map((item) => [item.criterion_id, item.statement])),
    runs: ofKind(artifacts, "sandbox-run").length,
    jobs: ofKind(artifacts, "engineering-job").map((item) => idPart(item.artifact_id)),
  };
}

function RunResult({ scenarioId, run, plan }: { scenarioId: string; run: Run; plan: Plan }) {
  const tone: Tone = run.code_verdict === "PASSED" ? "info" : "danger";
  return (
    <div>
      <h3>Technical result of run {run.run_id}</h3>
      <p>
        <StatusChip tone={tone} label={`Technical: the code run ${words(run.code_verdict).toLowerCase()}`} />
      </p>
      <p>This says whether the code ran. It does not say that any business decision was right.</p>
      {run.result_label ? <Banner tone="warning">This package is a scaffold, not a working proof of concept.</Banner> : null}
      {run.blocked_reason ? <Banner tone="danger">The run was blocked: {words(run.blocked_reason)}.</Banner> : null}
      <p>
        {run.observations.length} case results for {plan.test_cases.length} planned cases.
      </p>
      <Table
        caption="Case results of this run"
        rows={plan.test_cases}
        rowKey={(row) => row.test_id}
        emptyText="The plan has no case."
        columns={[
          { header: "Case", cell: (row) => row.description },
          {
            header: "Ran",
            cell: (row) => {
              const seen = run.observations.find((item) => item.case_id === row.test_id);
              if (!seen) {
                return <StatusChip tone="warning" label="No result in this run" />;
              }
              return (
                <>
                  <StatusChip tone={seen.status === "COMPLETED" ? "info" : "danger"} label={words(seen.status)} />
                  {seen.finding ? <p>{words(seen.finding)}</p> : null}
                  {seen.failure ? <p className="muted">{seen.failure.code}</p> : null}
                </>
              );
            },
          },
          {
            header: "Evidence",
            cell: (row) => (
              <EvidenceLinks
                scenarioId={scenarioId}
                of={row.test_id}
                refs={run.observations.find((item) => item.case_id === row.test_id)?.evidence_refs ?? []}
              />
            ),
          },
        ]}
      />
      <Tech>
        <pre>{JSON.stringify(run.observations, null, 2)}</pre>
      </Tech>
    </div>
  );
}

function BusinessVerdict({
  scenarioId,
  verdict,
  criteria,
}: {
  scenarioId: string;
  verdict: Verdict;
  /** Statements of the specification, by criterion code. */
  criteria: ReadonlyMap<string, string>;
}) {
  const counts = new Map<string, number>();
  for (const item of verdict.criteria) {
    counts.set(item.result, (counts.get(item.result) ?? 0) + 1);
  }
  // Everything that did not pass comes first.
  const rows = [...verdict.criteria].sort((a, b) => Number(a.result === "PASS") - Number(b.result === "PASS"));
  return (
    <div>
      {verdict.overall === "PASS" ? (
        <p>
          <StatusChip tone="ok" label="Business result: passed" />
        </p>
      ) : (
        <Banner tone="danger">
          Business result: {words(verdict.overall)}. This run is not a success. Check the criteria below before you use it.
        </Banner>
      )}
      <p>Criteria in this evaluation record: {[...counts].map(([result, n]) => `${words(result)} ${n}`).join(", ")}.</p>
      <Table
        caption="Criteria of the evaluation record"
        rows={rows}
        rowKey={(row) => row.criterion_id}
        emptyText="The record lists no criterion."
        columns={[
          {
            header: "Criterion",
            cell: (row) => (
              <>
                {criteria.get(row.criterion_id) ?? "Not named in the specification"} <code>({row.criterion_id})</code>
              </>
            ),
          },
          {
            header: "Result",
            cell: (row) => <StatusChip tone={row.result === "PASS" ? "ok" : "danger"} label={words(row.result)} />,
          },
          {
            header: "Evidence",
            cell: (row) => <EvidenceLinks scenarioId={scenarioId} of={row.criterion_id} refs={row.evidence_refs ?? []} />,
          },
        ]}
      />
    </div>
  );
}

export function Test({ scenarioId }: { scenarioId: string }) {
  const scope = useScope(scenarioId);
  const tests = useLoad(`tests ${scope.workspace} ${scenarioId}`, () => readTests(scope));
  const { ids, setIds, missing } = useRunIds(scenarioId);
  const [job, setJob] = useState("");
  const [run, setRun] = useState<Run>();
  const [verdict, setVerdict] = useState<Verdict>();
  const [turn, setTurn] = useState(0);
  const runAction = useAction();
  const verdictAction = useAction();
  const options = { workspace: scope.workspace };

  return (
    <ScreenFrame title="Sandbox tests" scenarioId={scenarioId} stateKey={turn}>
      <GeneratedNotCertifiedBanner />
      <Load state={tests} label="the test plan">
        {({ plan, criteria, runs, jobs }) => {
          const chosen = job || jobs.at(-1) || "";
          return (
            <>
              <Banner tone="warning">
                {runs === 0 && !run ? "Not tested yet." : "Sandbox runs are recorded. A recorded run is not a certification."}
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
                    { header: "Code", cell: (row) => <code>{row.test_id}</code> },
                  ]}
                />
              ) : (
                <EmptyState title="No test plan yet">
                  <p>Make the test plan from the command line or an IDE after the blueprint is approved.</p>
                </EmptyState>
              )}
              <h2>Run the sandbox tests</h2>
              <RunIdFields ids={ids} onChange={setIds} />
              <Field label="Build job">
                {(control) => (
                  <select {...control} value={chosen} onChange={(e) => setJob(e.target.value)}>
                    {jobs.map((id) => (
                      <option key={id} value={id}>
                        {id}
                      </option>
                    ))}
                  </select>
                )}
              </Field>
              <Button
                authority="L2"
                disabledReason={
                  !plan
                    ? "There is no test plan."
                    : !chosen
                      ? "There is no build job."
                      : ids.runId.trim()
                        ? undefined
                        : "Enter a run ID."
                }
                onClick={() =>
                  runAction.run(async () => {
                    const { record } = await scope.client.call(
                      "run_sandbox",
                      {
                        workspace_id: scope.workspace,
                        scenario_id: scenarioId,
                        job_id: chosen,
                        run_id: ids.runId.trim(),
                        test_plan_ref: {
                          schema_id: (plan as Plan).schema_version,
                          artifact_id: (plan as Plan).artifact_id,
                          version: (plan as Plan).version,
                          canonical_digest: (plan as Plan).canonical_digest,
                        },
                      },
                      options,
                    );
                    setRun(record);
                    setTurn((value) => value + 1);
                    return "Sandbox run recorded. Read its results below.";
                  })
                }
              >
                Run sandbox tests
              </Button>
              <ActionFeedback action={runAction} />
              {run && plan ? <RunResult scenarioId={scenarioId} run={run} plan={plan} /> : null}
              {!run && runs > 0 ? (
                <NotAvailable what="Results of earlier runs" why="API v1 has no operation that reads a sandbox run." />
              ) : null}
              <h2>Business result (evaluation record)</h2>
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
                    setVerdict(record);
                    return "Evaluation record read.";
                  })
                }
              >
                Read the business result
              </Button>
              <ActionFeedback action={verdictAction} />
              {verdict ? (
                <BusinessVerdict scenarioId={scenarioId} verdict={verdict} criteria={criteria} />
              ) : (
                <p className="muted">No business result is loaded, so nothing here counts as a success.</p>
              )}
            </>
          );
        }}
      </Load>
    </ScreenFrame>
  );
}
