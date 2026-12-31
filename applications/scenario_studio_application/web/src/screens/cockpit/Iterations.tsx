// The recorded candidates of the mission in the order the server lists them.
import { StatusChip } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import { when } from "../common-c/words";
import { OpenRecord } from "../shared/record";
import { evaluationsOf, type Grant, type Progress } from "./requests";
import { say } from "./words";

function Cost({ grant, candidateId }: { grant: Grant | null; candidateId: string }) {
  const uses = grant?.uses.filter((use) => use.candidate_id === candidateId) ?? [];
  if (!grant || uses.length === 0) {
    return "Not recorded";
  }
  return (
    <ul>
      {uses.map((use) => (
        <li key={use.use_id}>
          {say(use.effect_class)}:{" "}
          {use.measured_cost === null ? "not recorded" : `${use.measured_cost} ${grant.envelope.cost_budget.currency}`}
        </li>
      ))}
    </ul>
  );
}

function Counters({ counters }: { counters: Progress["candidates"][number]["cost_counters"] }) {
  const runtime = counters?.runtime_ms_p50 ?? null;
  const cost = counters?.cost_total_minor ?? null;
  return (
    <ul>
      <li>Run time: {runtime === null ? "not recorded" : `${runtime} ms`}</li>
      <li>Total cost, smallest unit: {cost === null ? "not recorded" : cost}</li>
    </ul>
  );
}

export function Iterations({
  scenarioId,
  progress,
  grant,
}: {
  scenarioId: string;
  progress: Progress;
  /** `undefined` while the grant is not read. */
  grant: Grant | null | undefined;
}) {
  const champion = progress.mission.champion_candidate_id;
  return (
    <>
      <Table
        caption="Candidates of this mission"
        columns={[
          {
            header: "Candidate",
            cell: (row) => (
              <>
                {when(row.created_at)}, revision {row.candidate_revision}{" "}
                {row.candidate_id !== champion ? null : progress.championRuledOut ? (
                  <StatusChip tone="danger" label="Champion - ruled out" />
                ) : (
                  <StatusChip tone="ok" label="Champion" />
                )}
                <br />
                <code className="muted">{row.candidate_id}</code>
              </>
            ),
          },
          { header: "Where it is", cell: (row) => say(row.phase) },
          { header: "Meant to improve", cell: (row) => row.improvement_hypothesis ?? "Not recorded" },
          { header: "Design version", cell: (row) => row.blueprint_version ?? "Not recorded" },
          { header: "Build job", cell: (row) => (row.job_id ? <code>{row.job_id}</code> : "Not recorded") },
          {
            header: "Business result",
            cell: (row) => {
              const found = evaluationsOf(progress, row.candidate_id);
              return found.length === 0 ? (
                "Not recorded"
              ) : (
                <ul>
                  {found.map(({ run, evaluation }) => (
                    <li key={run.run_id}>
                      {say(evaluation.business_verdict)}, run of {when(run.finished_at)}{" "}
                      <OpenRecord
                        scenarioId={scenarioId}
                        target={evaluation.report_ref}
                        name={`Open the evaluation of ${when(run.finished_at)}`}
                      />
                    </li>
                  ))}
                </ul>
              );
            },
          },
          { header: "Recorded counters", cell: (row) => <Counters counters={row.cost_counters} /> },
          {
            header: "Measured cost, smallest unit",
            cell: (row) =>
              grant === undefined ? "Not read" : <Cost grant={grant} candidateId={row.candidate_id} />,
          },
        ]}
        rows={progress.candidates}
        rowKey={(row) => row.candidate_id}
        emptyText="No candidate is recorded for this mission yet."
      />
    </>
  );
}
