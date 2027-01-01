// SCR-10: the test plan, one sandbox run (technical) and the evaluation record (business), never mixed.
import { useState } from "react";
import { Banner, GeneratedNotCertifiedBanner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { Field } from "../../components/Field";
import { EmptyState } from "../../components/states";
import { StatusChip, type Tone } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import { idPart, latestOfKind, listArtifacts, ofKind, readVersion, type Schemas, type Scope } from "../shared/api";
import { useDraft } from "../common-c/drafts";
import { SfxError } from "../../api/errors";
import { Evaluate } from "./Evaluate";
import { Iteration } from "./Iteration";
import { PlanTests } from "./PlanTests";
import { bindingWords, handlingWords } from "../common-c/rules";
import { when } from "../common-c/words";
import { useAction, useLoad, useScope } from "../shared/hooks";
import { ActionFeedback, Load, ScreenFrame, Tech } from "../shared/parts";
import { EvidenceLinks } from "../shared/record";
import { ForRun, listRuns, type OfRun, RunChooser, useRunIds } from "../shared/runIds";
import { readRun } from "../shared/runReport";
import { words } from "../shared/words";

type Plan = Schemas["ScenarioTestPlan"];
type Run = Schemas["SandboxRunResult"];
type Verdict = Schemas["ScenarioEvaluationVerdict"];
type Unfinished = Schemas["UnfinishedRunSummary"];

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

/** The criteria in the words of the summary the run was made from; none when the run records no design version. */
async function criteriaOfRun(scope: Scope, runId: string): Promise<ReadonlyMap<string, string> | null> {
  const version = (await listRuns(scope)).find((item) => item.run_id === runId)?.blueprint_version;
  const [design] = ofKind(await listArtifacts(scope), "blueprint");
  if (!version || !design) {
    return null;
  }
  const { specification_ref: ref } = await readVersion<Schemas["ScenarioBlueprint"]>(scope, design.artifact_id, version);
  const spec = await readVersion<Schemas["BusinessScenarioSpecification"]>(scope, ref.artifact_id, ref.version);
  return new Map(spec.acceptance_criteria.map((item) => [item.criterion_id, item.statement]));
}

/** What the server knows of a started run that has no result: still going on, or stopped without one. */
function StartedRun({ run, onReload }: { run: Unfinished; onReload: () => void }) {
  return run.state === "IN_PROGRESS" ? (
    <Banner tone="info">
      <p>
        A sandbox run of this package has been in progress since {when(run.started_at)}. It has no result yet, and a second
        run cannot start until it ends. You may leave this page.
      </p>
      <Button onClick={onReload}>Check again</Button>
      <Tech>
        <p>
          Run <code>{run.run_id}</code>
        </p>
      </Tech>
    </Banner>
  ) : (
    <Banner tone="warning">
      <p>
        The sandbox run started {when(run.started_at)} stopped before it had a result. It says nothing about the package.
        You can start the tests again.
      </p>
      <Tech>
        <p>
          Run <code>{run.run_id}</code>
        </p>
      </Tech>
    </Banner>
  );
}

function RunResult({ scope, run, outputsOmitted }: { scope: Scope; run: Run; outputsOmitted: boolean }) {
  const { scenarioId } = scope;
  // The plan this run executed; a newer plan may have other cases.
  const ref = run.test_plan_ref;
  const executed = useLoad(`plan ${scope.workspace} ${scenarioId} ${ref.artifact_id} ${ref.version}`, () =>
    readVersion<Plan>(scope, ref.artifact_id, ref.version),
  );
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
      <Load state={executed} label="the test plan of this run">
        {(plan) => <CaseResults scenarioId={scenarioId} run={run} plan={plan} />}
      </Load>
      {outputsOmitted ? (
        <p>The record is too large to be shown whole: the outputs of the tested package are left out.</p>
      ) : null}
      <Tech>
        <pre>{JSON.stringify(run.observations, null, 2)}</pre>
      </Tech>
    </div>
  );
}

function CaseResults({ scenarioId, run, plan }: { scenarioId: string; run: Run; plan: Plan }) {
  return (
    <>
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
    </>
  );
}

/** Which rule the chosen run exercised. "Ran" is technical; the result of a case is the business evaluation of it. */
function RuleChecks({ scope, runId }: { scope: Scope; runId: string }) {
  const checks = useLoad(`rule checks ${scope.workspace} ${scope.scenarioId} ${runId}`, async () => {
    const { record } = await scope.client.call(
      "read_rule_checks",
      { workspace_id: scope.workspace, scenario_id: scope.scenarioId, run_id: runId },
      { workspace: scope.workspace },
    );
    return record;
  });
  return (
    <section aria-label="Rules in this run">
      <h2>Which rules did this run check?</h2>
      <Load state={checks} label="the rules of this run">
        {({ rules }) => {
          const unchecked = rules.filter((item) => item.run_note);
          return (
            <>
              {unchecked.length > 0 ? (
                <Banner tone="warning">
                  <p>Statements not checked by this run. Nothing in this run says whether they work:</p>
                  <ul>
                    {unchecked.map(({ rule, run_note }) => (
                      <li key={`${rule.kind} ${rule.requirement_id}`} className="user-text">
                        {rule.text} - {run_note}
                        {rule.test_note ? `, ${rule.test_note}` : ""}
                      </li>
                    ))}
                  </ul>
                </Banner>
              ) : null}
              <Table
                caption="Statements of the design this run executed"
                rows={rules}
                rowKey={(row) => `${row.rule.kind} ${row.rule.requirement_id}`}
                emptyText="The design lists no statement."
                columns={[
                  { header: "Statement", cell: (row) => <span className="user-text">{row.rule.text}</span> },
                  { header: "Carried out by", cell: (row) => bindingWords(row.rule) },
                  {
                    header: "Cases",
                    cell: (row) =>
                      row.results.length === 0
                        ? (row.rule.test_note ?? "no test case is linked")
                        : row.results.map((item) => (
                            <p key={item.test_id}>
                              <code>{item.test_id}</code>:{" "}
                              {item.observed_status ? words(item.observed_status).toLowerCase() : "no result in this run"};
                              business evaluation:{" "}
                              {item.result ? words(item.result).toLowerCase() : "no evaluation judged this case"}
                            </p>
                          )),
                  },
                  { header: "This run", cell: (row) => row.run_note ?? "ran at least one linked case" },
                ]}
              />
            </>
          );
        }}
      </Load>
    </section>
  );
}

function BusinessVerdict({ scope, runId, verdict }: { scope: Scope; runId: string; verdict: Verdict }) {
  const { scenarioId } = scope;
  const criteria = useLoad(`criteria ${scope.workspace} ${scenarioId} ${runId}`, () => criteriaOfRun(scope, runId));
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
      <Load state={criteria} label="the words of the criteria">
        {(found) =>
          found ? null : (
            <p>
              The design version of this run is not recorded, so the criteria are shown by code only. The newest summary may
              word them differently.
            </p>
          )
        }
      </Load>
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
                {criteria.data ? (criteria.data.get(row.criterion_id) ?? "Not named in the specification") : "Words not shown"}{" "}
                <code>({row.criterion_id})</code>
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
                <Field
                  label="ID of the new run"
                  hint="Studio proposes one. After a failed attempt keep it, so the service knows it is the same run."
                >
                  {(control) => (
                    <input {...control} type="text" value={newRunId} onChange={(event) => setNewRunId(event.target.value)} />
                  )}
                </Field>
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
