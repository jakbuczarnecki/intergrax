// The recorded candidates of the mission in the order the server lists them.
import { StatusChip } from "../../components/StatusChip";
import { RuledOut } from "./RuledOut";
import { Table } from "../../components/Table";
import { useWords } from "../shared/words";
import { useTexts } from "../../language/context";
import { cockpitScreenTexts } from "../../language/catalog/screens/cockpit";
import { OpenRecord } from "../shared/record";
import { evaluationsOf, type Grant, type Progress } from "./requests";
import { useMissionWords } from "./words";

function Cost({ grant, candidateId }: { grant: Grant | null; candidateId: string }) {
  const t = useTexts(cockpitScreenTexts);
  const { say } = useMissionWords();
  const uses = grant?.uses.filter((use) => use.candidate_id === candidateId) ?? [];
  if (!grant || uses.length === 0) {
    return t.notRecordedCell;
  }
  return (
    <ul>
      {uses.map((use) => (
        <li key={use.use_id}>
          {say(use.effect_class)}:{" "}
          {use.measured_cost === null ? t.notRecorded : `${use.measured_cost} ${grant.envelope.cost_budget.currency}`}
        </li>
      ))}
    </ul>
  );
}

function Counters({ counters }: { counters: Progress["candidates"][number]["cost_counters"] }) {
  const t = useTexts(cockpitScreenTexts);
  const runtime = counters?.runtime_ms_p50 ?? null;
  const cost = counters?.cost_total_minor ?? null;
  return (
    <ul>
      <li>{t.runTime(runtime)}</li>
      <li>{t.totalCost(cost)}</li>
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
  const t = useTexts(cockpitScreenTexts);
  const { when } = useWords();
  const { say } = useMissionWords();
  return (
    <>
      <Table
        caption={t.candidatesCaption}
        columns={[
          {
            header: t.candidate,
            cell: (row) => (
              <>
                {t.revision(when(row.created_at), row.candidate_revision)}{" "}
                {row.candidate_id !== champion ? null : progress.championRuledOut ? (
                  <RuledOut />
                ) : (
                  <StatusChip tone="ok" label={t.champion} />
                )}
                <br />
                <code className="muted">{row.candidate_id}</code>
              </>
            ),
          },
          { header: t.where, cell: (row) => say(row.phase) },
          { header: t.meant, cell: (row) => row.improvement_hypothesis ?? t.notRecordedCell },
          { header: t.designVersion, cell: (row) => row.blueprint_version ?? t.notRecordedCell },
          { header: t.buildJob, cell: (row) => (row.job_id ? <code>{row.job_id}</code> : t.notRecordedCell) },
          {
            header: t.businessResult,
            cell: (row) => {
              const found = evaluationsOf(progress, row.candidate_id);
              return found.length === 0 ? (
                t.notRecordedCell
              ) : (
                <ul>
                  {found.map(({ run, evaluation }) => (
                    <li key={run.run_id}>
                      {t.runOf(say(evaluation.business_verdict), when(run.finished_at))}{" "}
                      <OpenRecord
                        scenarioId={scenarioId}
                        target={evaluation.report_ref}
                        name={t.openEvaluation(when(run.finished_at))}
                      />
                    </li>
                  ))}
                </ul>
              );
            },
          },
          { header: t.counters, cell: (row) => <Counters counters={row.cost_counters} /> },
          {
            header: t.measuredCost,
            cell: (row) =>
              grant === undefined ? t.notRead : <Cost grant={grant} candidateId={row.candidate_id} />,
          },
        ]}
        rows={progress.candidates}
        rowKey={(row) => row.candidate_id}
        emptyText={t.noCandidate}
      />
    </>
  );
}
