import { Banner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { StatusChip, type Tone } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import { listArtifacts, ofKind, readVersion, type Schemas, type Scope } from "../shared/api";
import { listRuns } from "../shared/runIds";
import { useRuleWords } from "../shared/rules";
import { useWords } from "../shared/words";
import { testRunScreenTexts } from "../../language/catalog/screens/testRun";
import { useTexts } from "../../language/context";
import { useLoad } from "../shared/hooks";
import { Load, Tech } from "../shared/parts";
import { EvidenceLinks } from "../shared/record";
import { useParts } from "../shared/summaryParts";
import { useCodes } from "../shared/serverCodes";
import { ServiceSentence } from "../shared/ServiceSentence";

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
  const t = useTexts(testRunScreenTexts);
  const { when } = useWords();
  return run.state === "IN_PROGRESS" ? (
    <Banner tone="info">
      <p>{t.inProgressSince(when(run.started_at))}</p>
      <Button onClick={onReload}>{t.checkAgain}</Button>
      <Tech>
        <p>
          {t.run} <code>{run.run_id}</code>
        </p>
      </Tech>
    </Banner>
  ) : (
    <Banner tone="warning">
      <p>{t.stopped(when(run.started_at))}</p>
      <Tech>
        <p>
          {t.run} <code>{run.run_id}</code>
        </p>
      </Tech>
    </Banner>
  );
}

export function RunResult({ scope, run, outputsOmitted }: { scope: Scope; run: Run; outputsOmitted: boolean }) {
  const { scenarioId } = scope;
  const t = useTexts(testRunScreenTexts);
  const { words } = useWords();
  // The plan this run executed; a newer plan may have other cases.
  const ref = run.test_plan_ref;
  const executed = useLoad(`plan ${scope.workspace} ${scenarioId} ${ref.artifact_id} ${ref.version}`, () =>
    readVersion<Plan>(scope, ref.artifact_id, ref.version),
  );
  const tone: Tone = run.code_verdict === "PASSED" ? "info" : "danger";
  return (
    <div>
      <h3>{t.technicalResult(run.run_id)}</h3>
      <p>
        <StatusChip tone={tone} label={t.technicalChip(words(run.code_verdict).toLowerCase())} />
      </p>
      <p>{t.codeOnlySays}</p>
      {run.result_label ? <Banner tone="warning">{t.scaffold}</Banner> : null}
      {run.blocked_reason ? <Banner tone="danger">{t.blocked(words(run.blocked_reason))}</Banner> : null}
      <Load state={executed} label={t.planOfRun}>
        {(plan) => <CaseResults scenarioId={scenarioId} run={run} plan={plan} />}
      </Load>
      {outputsOmitted ? <p>{t.outputsOmitted}</p> : null}
      <Tech>
        <pre>{JSON.stringify(run.observations, null, 2)}</pre>
      </Tech>
    </div>
  );
}

function CaseResults({ scenarioId, run, plan }: { scenarioId: string; run: Run; plan: Plan }) {
  const t = useTexts(testRunScreenTexts);
  const { words } = useWords();
  return (
    <>
      <p>{t.caseCount(run.observations.length, plan.test_cases.length)}</p>
      <Table
        caption={t.caseResults}
        rows={plan.test_cases}
        rowKey={(row) => row.test_id}
        emptyText={t.planEmpty}
        columns={[
          { header: t.caseColumn, cell: (row) => row.description },
          {
            header: t.ran,
            cell: (row) => {
              const seen = run.observations.find((item) => item.case_id === row.test_id);
              if (!seen) {
                return <StatusChip tone="warning" label={t.noResult} />;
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
            header: t.evidence,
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
  const t = useTexts(testRunScreenTexts);
  const { words } = useWords();
  const { bindingWords } = useRuleWords();
  const { serverText } = useCodes();
  const checks = useLoad(`rule-checks ${scope.workspace} ${scope.scenarioId} ${runId}`, async () => {
    const { record } = await scope.client.call(
      "read_rule_checks",
      { workspace_id: scope.workspace, scenario_id: scope.scenarioId, run_id: runId },
      { workspace: scope.workspace },
    );
    return record;
  });
  return (
    <section aria-label={t.rulesRegion}>
      <h2>{t.rulesHeading}</h2>
      <Load state={checks} label={t.rulesOfRun}>
        {({ rules }) => {
          const unchecked = rules.filter((item) => item.run_note);
          return (
            <>
              {unchecked.length > 0 ? (
                <Banner tone="warning">
                  <p>{t.unchecked}</p>
                  <ul>
                    {unchecked.map(({ rule, run_note }) => (
                      <li key={`${rule.kind} ${rule.requirement_id}`} className="user-text">
                        {rule.text} - <ServiceSentence message={run_note ?? ""} source={run_note} />
                        {rule.test_note ? (
                          <>
                            , <ServiceSentence message={rule.test_note} />
                          </>
                        ) : null}
                      </li>
                    ))}
                  </ul>
                </Banner>
              ) : null}
              <Table
                caption={t.statementsCaption}
                rows={rules}
                rowKey={(row) => `${row.rule.kind} ${row.rule.requirement_id}`}
                emptyText={t.noStatement}
                columns={[
                  { header: t.statement, cell: (row) => <span className="user-text">{row.rule.text}</span> },
                  { header: t.carriedOutBy, cell: (row) => bindingWords(row.rule) },
                  {
                    header: t.cases,
                    cell: (row) =>
                      row.results.length === 0
                        ? row.rule.test_note
                          ? serverText(row.rule.test_note)
                          : t.noLinkedCase
                        : row.results.map((item) => (
                            <p key={item.test_id}>
                              <code>{item.test_id}</code>
                              {t.observed(
                                item.observed_status ? words(item.observed_status).toLowerCase() : t.noResultHere,
                                item.result ? words(item.result).toLowerCase() : t.noEvaluation,
                              )}
                            </p>
                          )),
                  },
                  { header: t.thisRun, cell: (row) => (row.run_note ? <ServiceSentence message={row.run_note} /> : t.ranLinked) },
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
  const t = useTexts(testRunScreenTexts);
  const { words } = useWords();
  const { SUCCESS_CHECK } = useParts();
  const criteria =useLoad(`criteria ${scope.workspace} ${scenarioId} ${runId}`, () => criteriaOfRun(scope, runId));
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
          <StatusChip tone="ok" label={t.passed} />
        </p>
      ) : (
        <Banner tone="danger">{t.notPassed(words(verdict.overall))}</Banner>
      )}
      <p>{t.checksInRecord} {[...counts].map(([result, n]) => `${words(result)} ${n}`).join(", ")}.</p>
      <Load state={criteria} label={t.wordsOfChecks}>
        {(found) => (found ? null : <p>{t.noDesignVersion}</p>)}
      </Load>
      <Table
        caption={t.checksCaption}
        rows={rows}
        rowKey={(row) => row.criterion_id}
        emptyText={t.noCheck}
        columns={[
          {
            header: SUCCESS_CHECK,
            cell: (row) => (
              <>
                {named ? (named.get(row.criterion_id) ?? t.notNamed) : t.wordsNotShown}{" "}
                <code>({row.criterion_id})</code>
              </>
            ),
          },
          {
            header: t.result,
            cell: (row) => <StatusChip tone={row.result === "PASS" ? "ok" : "danger"} label={words(row.result)} />,
          },
          {
            header: t.evidence,
            cell: (row) => <EvidenceLinks scenarioId={scenarioId} of={row.criterion_id} refs={row.evidence_refs ?? []} />,
          },
        ]}
      />
    </div>
  );
}
