import { Banner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { StatusChip, type Tone } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import { listArtifacts, ofKind, readVersion, type Schemas, type Scope } from "../shared/api";
import { listRuns } from "../shared/runIds";
import { bindingWords } from "../shared/rules";
import { when, words } from "../shared/words";
import { useLoad } from "../shared/hooks";
import { Load, Tech } from "../shared/parts";
import { EvidenceLinks } from "../shared/record";
import { SUCCESS_CHECK } from "../shared/summaryParts";
import { serverText } from "../shared/serverCodes";

/** The criteria in the words of the summary the run was made from; none when the run records no design version. */
export async function criteriaOfRun(scope: Scope, runId: string): Promise<ReadonlyMap<string, string> | null> {
  const version = (await listRuns(scope)).find((item) => item.run_id === runId)?.blueprint_version;
  const [design] = ofKind(await listArtifacts(scope), "blueprint");
  if (!version || !design) {
    return null;
  }
  const { specification_ref: ref } = await readVersion<Schemas["ScenarioBlueprint"]>(scope, design.artifact_id, version);
  const spec = await readVersion<Schemas["BusinessScenarioSpecification"]>(scope, ref.artifact_id, ref.version);
  return new Map(spec.acceptance_criteria.map((item) => [item.criterion_id, item.statement]));
}

export type Plan = Schemas["ScenarioTestPlan"];

export type Run = Schemas["SandboxRunResult"];

export type Verdict = Schemas["ScenarioEvaluationVerdict"];

type Unfinished = Schemas["UnfinishedRunSummary"];

/** What the server knows of a started run that has no result: still going on, or stopped without one. */
export function StartedRun({ run, onReload }: { run: Unfinished; onReload: () => void }) {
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

export function RunResult({ scope, run, outputsOmitted }: { scope: Scope; run: Run; outputsOmitted: boolean }) {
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
                  {seen.failure ? (
                    <p className="muted">
                      <code>{seen.failure.code}</code>
                    </p>
                  ) : null}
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
export function RuleChecks({ scope, runId }: { scope: Scope; runId: string }) {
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
                        {rule.test_note ? `, ${serverText(rule.test_note)}` : ""}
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
                        ? serverText(row.rule.test_note ?? "no test case is linked")
                        : row.results.map((item) => (
                            <p key={item.test_id}>
                              <code>{item.test_id}</code>:{" "}
                              {item.observed_status ? words(item.observed_status).toLowerCase() : "no result in this run"};
                              business evaluation:{" "}
                              {item.result ? words(item.result).toLowerCase() : "no evaluation judged this case"}
                            </p>
                          )),
                  },
                  { header: "This run", cell: (row) => serverText(row.run_note ?? "ran at least one linked case") },
                ]}
              />
            </>
          );
        }}
      </Load>
    </section>
  );
}

export function BusinessVerdict({ scope, runId, verdict }: { scope: Scope; runId: string; verdict: Verdict }) {
  const { scenarioId } = scope;
  const criteria = useLoad(`criteria ${scope.workspace} ${scenarioId} ${runId}`, () => criteriaOfRun(scope, runId));
  const named = criteria.data ?? criteria.kept;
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
          Business result: {words(verdict.overall)}. This run is not a success.
          Check the success checks below before you use it.
        </Banner>
      )}
      <p>Success checks in this evaluation record:{" "}
      {[...counts].map(([result, n]) => `${words(result)} ${n}`).join(", ")}.</p>
      <Load state={criteria} label="the words of the success checks">
        {(found) =>
          found ? null : (
            <p>
              The design version of this run is not recorded, so the success checks are shown by code only.
              The newest summary may
              word them differently.
            </p>
          )
        }
      </Load>
      <Table
        caption="Success checks of the evaluation record"
        rows={rows}
        rowKey={(row) => row.criterion_id}
        emptyText="The record lists no success check."
        columns={[
          {
            header: SUCCESS_CHECK,
            cell: (row) => (
              <>
                {named ? (named.get(row.criterion_id) ?? "Not named in the summary")
                  : "Words not shown"}{" "}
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
