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
import { when, words } from "../shared/words";
import { Submit } from "./Submit";
import { serverText } from "../shared/serverCodes";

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

// The service stores the code of a refusal, not its text; these codes need a person outside Studio.
const REFUSALS: Partial<Record<string, string>> = {
  "sfx.engineering.workspace_refused":
    "The folder for generated code was refused: it is missing, lies inside the platform repository or already holds other content. Ask the person who runs this host.",
  "sfx.engineering.workspace_path_too_long":
    "A generated file path is too long for this machine. Ask the person who runs this host for a shorter folder for generated code.",
};

// The service returns an ended job unchanged, so the button would do nothing.
const ENDED: Partial<Record<Job["job_state"], string>> = {
  SUCCEEDED: "This job is finished.",
  FAILED: "This job has ended. To build again, submit the approved design again below.",
  DEAD_LETTERED: "This job has ended. To build again, submit the approved design again below.",
};

function JobPanel({ scope, job, onChanged }: { scope: Scope; job: Job; onChanged: () => void }) {
  const run = useAction();
  const checks = useAction();
  const [safety, setSafety] = useState<Schemas["SafetyReportRecord"]>();
  const jobId = idPart(job.artifact_id);
  const body = { workspace_id: scope.workspace, scenario_id: scope.scenarioId, job_id: jobId };
  const options = { workspace: scope.workspace };

  return (
    <article className="panel">
      <h2>
        Build job: {words(job.mode)} <StatusChip tone={TONES[job.job_state]} label={words(job.job_state)} />
      </h2>
      <p>
        Recorded {when(job.created_at)}. Attempt {job.attempt} of {job.max_attempts}.
      </p>
      {job.failure ? (
        <div className="tone-danger">
          <p>Failure: {REFUSALS[job.failure.code] ?? serverText(job.failure.message)}</p>
          <Tech>
            {REFUSALS[job.failure.code] ? <p>{job.failure.message}</p> : null}
            <code>{job.failure.code}</code>
          </Tech>
        </div>
      ) : null}
      {job.output ? (
        <p>
          Package {job.output.package.package_id} {job.output.package.package_version}
        </p>
      ) : (
        <NotAvailable what="Package" why="The job has delivered no output." />
      )}
      <Tech>
        <DescriptionList>
          <Term name="Job ID">
            <code>{jobId}</code>
          </Term>
          <Term name="Request it builds">
            <RefLine reference={job.handoff_request_ref} />
          </Term>
          {job.sef_job_ref ? (
            <Term name="SEF job">
              <code>{job.sef_job_ref.job_id}</code>
            </Term>
          ) : null}
          {job.output ? (
            <>
              <Term name="Package checksum">
                <Digest value={job.output.package.package_checksum} />
              </Term>
              <Term name="Generated files digest">
                <Digest value={job.output.generated_tree_digest} />
              </Term>
            </>
          ) : null}
        </DescriptionList>
      </Tech>
      <Button
        authority="L2"
        disabledReason={ENDED[job.job_state]}
        onClick={() =>
          run.run(async () => {
            const { record } = await scope.client.call("run_job", body, options);
            onChanged();
            return "job_state" in record ? `The job is now: ${words(record.job_state)}.` : "The job was run.";
          })
        }
      >
        Run this job
      </Button>
      <p className="muted">Runs the recorded job in its own workspace and records the outcome.</p>
      <ActionFeedback action={run} />
      <Button
        authority="L1"
        disabledReason={job.output ? undefined : "Security checks need a delivered package."}
        onClick={() =>
          checks.run(async () => {
            const { record } = await scope.client.call("check_safety", body, options);
            setSafety(record);
            return "Security checks recorded.";
          })
        }
      >
        Run security checks
      </Button>
      <ActionFeedback action={checks} />
      {safety ? (
        <Table
          caption="Security checks"
          rows={safety.report.results}
          rowKey={(row) => row.gate}
          emptyText="The report lists no check."
          columns={[
            { header: "Check", cell: (row) => <Code value={row.gate} /> },
            { header: "Result", cell: (row) => <StatusChip tone={GATE_TONES[row.status]} label={words(row.status)} /> },
            {
              header: "Findings",
              cell: (row) =>
                row.findings.length === 0 ? (
                  "none listed"
                ) : (
                  <ul>
                    {row.findings.map((finding) => (
                      <li key={`${finding.path}:${finding.line}:${finding.code}`}>
                        {finding.detail} ({finding.path}, line {finding.line})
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
  const [turn, setTurn] = useState(0);
  const jobs = useLoad(`jobs ${scope.workspace} ${scenarioId}`, () => readJobs(scope));
  const changed = () => {
    setTurn((value) => value + 1);
    jobs.reload();
  };
  return (
    <ScreenFrame title="Build" scenarioId={scenarioId} stateKey={turn}>
      <GeneratedNotCertifiedBanner />
      <Load state={jobs} label="build jobs">
        {(found) =>
          found.length === 0 ? (
            <EmptyState title="No build job yet">
              <p>A job is created when an approved design is submitted.</p>
            </EmptyState>
          ) : (
            found.map((job) => <JobPanel key={job.artifact_id} scope={scope} job={job} onChanged={changed} />)
          )
        }
      </Load>
      <Submit scope={scope} turn={turn} onSubmitted={changed} />
      <NotAvailable what="Build log and step list" why="API v1 records neither." />
    </ScreenFrame>
  );
}
