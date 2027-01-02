// SCR-09: the engineering job as the server records it, and the actions that move it.
import { useState } from "react";
import { DescriptionList, Term } from "../../components/DescriptionList";
import { GeneratedNotCertifiedBanner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { Digest } from "../../components/Digest";
import { EmptyState } from "../../components/states";
import { StatusChip, type Tone } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import { idPart, listArtifacts, ofKind, type Schemas, type Scope } from "../shared/api";
import { useAction, useLoad, useScope } from "../shared/hooks";
import { ActionFeedback, Code, Load, NotAvailable, RefLine, ScreenFrame, Tech } from "../shared/parts";
import { useWords } from "../shared/words";
import { Submit } from "./Submit";
import { useCodes } from "../shared/serverCodes";
import { buildJobTexts } from "../../language/catalog/screens/buildJob";
import { useLanguage, useTexts } from "../../language/context";
import { ServiceText } from "../shared/ServiceSentence";
import { refusalWords } from "../shared/serviceWords";
import { SOURCE_LANGUAGE } from "../../language/language";
import type { ReactNode } from "react";

type Job = Schemas["EngineeringJobRecord"];

export async function readJobs(scope: Scope): Promise<Job[]> {
  const jobs: Job[] = [];
  for (const item of ofKind(await listArtifacts(scope), "engineering-job")) {
    const { record } = await scope.client.call(
      "show_job",
      { workspace_id: scope.workspace, scenario_id: scope.scenarioId, job_id: idPart(item.artifact_id) },
      { workspace: scope.workspace },
    );
    jobs.push(record);
  }
  return jobs;
}

const TONES: Record<Job["job_state"], Tone> = {
  QUEUED: "neutral",
  RUNNING: "info",
  WAITING: "warning",
  SUCCEEDED: "ok",
  FAILED: "danger",
  DEAD_LETTERED: "danger",
};

const GATE_TONES: Record<Schemas["GateStatus"], Tone> = { PASSED: "ok", FAILED: "danger", ERRORED: "danger" };

function JobPanel({ scope, job, onChanged }: { scope: Scope; job: Job; onChanged: () => void }) {
  const t = useTexts(buildJobTexts);
  const { when, words } = useWords();
  const { codeWords, serverText } = useCodes();
  const { language } = useLanguage();
  // The service stores the code of a refusal, not its text; these codes need a person outside Studio.
  const refusals: Partial<Record<string, string>> = t.refusal;
  const causes: Partial<Record<string, string>> = t.cause;
  const areas: Partial<Record<string, string>> = t.findingArea;
  /** The words of the code; else the sentence of the service, marked as its own text outside the source language. */
  const cause = (failure: NonNullable<Job["failure"]>): ReactNode => {
    const curated = refusals[failure.code] ?? causes[failure.code];
    if (curated !== undefined) {
      return curated;
    }
    const named = codeWords(failure.code);
    if (language === SOURCE_LANGUAGE) {
      return named ?? serverText(failure.message);
    }
    return (
      <>
        {named ?? refusalWords(language, failure.code) ?? t.causeUnknown} <ServiceText message={failure.message} />
      </>
    );
  };
  // The service returns an ended job unchanged, so the button would do nothing.
  const ended: Partial<Record<Job["job_state"], string>> = t.ended;
  const run = useAction();
  const checks = useAction();
  const [safety, setSafety] = useState<Schemas["SafetyReportRecord"]>();
  const jobId = idPart(job.artifact_id);
  const body = { workspace_id: scope.workspace, scenario_id: scope.scenarioId, job_id: jobId };
  const options = { workspace: scope.workspace };

  return (
    <article className="panel">
      <h2>
        {t.jobHeading(words(job.mode))} <StatusChip tone={TONES[job.job_state]} label={words(job.job_state)} />
      </h2>
      <p>{t.recorded(when(job.created_at), job.attempt, job.max_attempts)}</p>
      {job.failure ? (
        <div className="tone-danger">
          <p>
            {t.failure("")}
            {cause(job.failure)}
          </p>
          <Tech>
            <p lang={SOURCE_LANGUAGE}>{job.failure.message}</p>
            <code>{job.failure.code}</code>
          </Tech>
        </div>
      ) : null}
      {job.output ? (
        <p>{t.packageOf(job.output.package.package_id, job.output.package.package_version)}</p>
      ) : (
        <NotAvailable what={t.packageWord} why={t.noOutput} />
      )}
      <Tech>
        <DescriptionList>
          <Term name={t.jobId}>
            <code>{jobId}</code>
          </Term>
          <Term name={t.request}>
            <RefLine reference={job.handoff_request_ref} />
          </Term>
          {job.sef_job_ref ? (
            <Term name={t.sefJob}>
              <code>{job.sef_job_ref.job_id}</code>
            </Term>
          ) : null}
          {job.output ? (
            <>
              <Term name={t.checksum}>
                <Digest value={job.output.package.package_checksum} />
              </Term>
              <Term name={t.treeDigest}>
                <Digest value={job.output.generated_tree_digest} />
              </Term>
            </>
          ) : null}
        </DescriptionList>
      </Tech>
      <Button
        authority="L2"
        disabledReason={ended[job.job_state]}
        onClick={() =>
          run.run(async () => {
            const { record } = await scope.client.call("run_job", body, options);
            onChanged();
            return "job_state" in record ? t.jobNow(words(record.job_state)) : t.jobRun;
          })
        }
      >
        {t.runJob}
      </Button>
      <p className="muted">{t.runJobExplains}</p>
      <ActionFeedback action={run} />
      <Button
        authority="L1"
        disabledReason={job.output ? undefined : t.checksNeedPackage}
        onClick={() =>
          checks.run(async () => {
            const { record } = await scope.client.call("check_safety", body, options);
            setSafety(record);
            return t.checksRecorded;
          })
        }
      >
        {t.runChecks}
      </Button>
      <ActionFeedback action={checks} />
      {safety ? (
        <Table
          caption={t.checks}
          rows={safety.report.results}
          rowKey={(row) => row.gate}
          emptyText={t.noCheck}
          columns={[
            { header: t.check, cell: (row) => <Code value={row.gate} text={words(row.gate)} /> },
            { header: t.result, cell: (row) => <StatusChip tone={GATE_TONES[row.status]} label={words(row.status)} /> },
            {
              header: t.findings,
              cell: (row) =>
                row.findings.length === 0 ? (
                  t.noneListed
                ) : (
                  <ul>
                    {row.findings.map((finding) => (
                      <li key={`${finding.path}:${finding.line}:${finding.code}`}>
                        {t.finding(areas[finding.code.split(".")[2] ?? ""] ?? t.findingOther, finding.path, finding.line)}
                        <Tech>
                          <p>{t.findingTechnical}</p>
                          <p lang={SOURCE_LANGUAGE}>{finding.detail}</p>
                          <code>{finding.code}</code>
                        </Tech>
                      </li>
                    ))}
                  </ul>
                ),
            },
          ]}
        />
      ) : null}
    </article>
  );
}

export function Build({ scenarioId }: { scenarioId: string }) {
  const scope = useScope(scenarioId);
  const t = useTexts(buildJobTexts);
  const [turn, setTurn] = useState(0);
  const jobs = useLoad(`jobs ${scope.workspace} ${scenarioId}`, () => readJobs(scope));
  const changed = () => {
    setTurn((value) => value + 1);
    jobs.reload();
  };
  return (
    <ScreenFrame title={t.title} scenarioId={scenarioId} stateKey={turn}>
      <GeneratedNotCertifiedBanner />
      <Load state={jobs} label={t.buildJobs}>
        {(found) =>
          found.length === 0 ? (
            <EmptyState title={t.noJobTitle}>
              <p>{t.noJobText}</p>
            </EmptyState>
          ) : (
            found.map((job) => <JobPanel key={job.artifact_id} scope={scope} job={job} onChanged={changed} />)
          )
        }
      </Load>
      <Submit scope={scope} turn={turn} onSubmitted={changed} />
      <NotAvailable what={t.logName} why={t.logWhy} />
    </ScreenFrame>
  );
}
