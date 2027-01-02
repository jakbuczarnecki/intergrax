// What the server says about the mission: state, mode, goal, limits and acceptance criteria. Nothing is derived.
import type { ReactNode } from "react";
import { Digest } from "../../components/Digest";
import { StatusChip } from "../../components/StatusChip";
import { RuledOut } from "./RuledOut";
import { Table } from "../../components/Table";
import { useParts } from "../shared/summaryParts";
import { useWords } from "../shared/words";
import { useTexts } from "../../language/context";
import { cockpitScreenTexts } from "../../language/catalog/screens/cockpit";
import { ServerCode } from "../shared/ServerCode";
import { useCodes } from "../shared/serverCodes";
import { NotAvailable, Tech } from "../shared/parts";
import type { Checklist, Grant, GrantStatus, Mission, MissionStatus } from "./requests";
import { useMissionWords } from "./words";

export function StateBadge({ status }: { status: MissionStatus }) {
  const interventions = status.interventions ?? [];
  const t = useTexts(cockpitScreenTexts);
  const { when } = useWords();
  const { say, missionState } = useMissionWords();
  const { UNKNOWN_CODE } = useCodes();
  return (
    <>
      <div>
        <StatusChip {...(missionState[status.state] ?? { tone: "neutral", label: UNKNOWN_CODE })} />{" "}
        {status.stop_code ? (
          <>
            <ServerCode value={status.stop_code} />.{" "}
          </>
        ) : null}
        {status.reason ? (
          <>
            {t.recordedReason} {status.stop_code ? <ServerCode value={status.reason} /> : status.reason}
          </>
        ) : (
          t.noReason
        )}
      </div>
      {interventions.length > 0 ? (
        <Table
          caption={t.heldCaption}
          columns={[
            { header: t.column.state, cell: (row) => missionState[row.state]?.label ?? say(row.state) },
            { header: t.column.since, cell: (row) => t.by(when(row.raised_at), row.requested_by) },
            { header: t.column.why, cell: (row) => (
              row.reason_code === row.state ? t.noCodeRecorded : <ServerCode value={row.reason_code} />
            ) },
            {
              header: t.column.until,
              cell: (row) =>
                row.resolved_at ? t.by(when(row.resolved_at), row.resolved_by ?? t.notRecorded) : t.stillInState,
            },
          ]}
          rows={interventions}
          rowKey={(row) => String(row.mission_version)}
          emptyText={t.none}
        />
      ) : null}
      <Tech>
        <p>
          {t.techState} <code>{status.state}</code>, {t.techStopCode} <code>{status.stop_code ?? t.noneWord}</code>, {t.techMission}{" "}
          <code>{status.mission_id}</code>
        </p>
      </Tech>
    </>
  );
}

const MODES = ["MANUAL", "ASSISTED", "BOUNDED_AUTONOMOUS"] as const;

export function Mode({ mission }: { mission: Mission }) {
  const t = useTexts(cockpitScreenTexts);
  const { MODE_MEANS } = useWords();
  const { say } = useMissionWords();
  return (
    <>
      <ul>
        {MODES.map((mode) => (
          <li key={mode} aria-current={mission.execution_mode === mode ? "true" : undefined}>
            <strong>{say(mode)}</strong>{" "}
            {mission.execution_mode === mode ? <StatusChip tone="info" label={t.thisMission} /> : null}{" "}
            {mode === "BOUNDED_AUTONOMOUS" ? <StatusChip tone="neutral" label={t.disabled} /> : null} {MODE_MEANS[mode]}
          </li>
        ))}
      </ul>
      <p className="muted">{t.modeFixed}</p>
      <Tech>
        <p>{t.boundedOff}</p>
      </Tech>
    </>
  );
}

export function Goal({ mission }: { mission: Mission }) {
  const t = useTexts(cockpitScreenTexts);
  const { when } = useWords();
  const { missionPhase } = useCodes();
  return (
    <>
      <p>
        {t.phaseLine(
          missionPhase(mission),
          when(mission.created_at),
          when(mission.updated_at),
          mission.blueprint_version ?? t.notRecorded,
        )}
      </p>
      {mission.phase === "GOAL_LOCKED" && mission.execution_mode !== "BOUNDED_AUTONOMOUS" ? (
        <p className="muted">{t.goalFixedNote}</p>
      ) : null}
      <p>
        {t.goalOfMission} {mission.goal_digest ? <Digest value={mission.goal_digest} /> : t.notRecorded}
      </p>
    </>
  );
}

function Meter({
  name,
  text,
  value,
  min = 0,
  max,
}: {
  name: string;
  text: ReactNode;
  value?: number;
  min?: number;
  max?: number;
}) {
  return (
    <li>
      <strong>{name}</strong>: {text}{" "}
      {value !== undefined && max !== undefined && max > min ? (
        <meter aria-label={name} min={min} max={max} value={value} />
      ) : null}
    </li>
  );
}

export function GrantPanel({ data }: { data: { status: GrantStatus; grant: Grant } | null }) {
  const t = useTexts(cockpitScreenTexts);
  const { when, who } = useWords();
  const { say, grantState } = useMissionWords();
  if (!data) {
    return (
      <>
        <p>{t.noGrant}</p>
        <NotAvailable what={t.noLimits} why={t.partOfGrant} />
      </>
    );
  }
  const { status, grant } = data;
  const { envelope } = grant;
  const { currency, max_amount: maxCost } = envelope.cost_budget;
  const known = status.consumption_known;
  return (
    <>
      <p>
        <StatusChip {...(grantState[status.state] ?? { tone: "neutral", label: say(status.state) })} />{" "}
        {t.recordedLine(when(grant.recorded_at), who(grant.recorded_by), when(grant.expires_at))}
      </p>
      {grant.revoked_at ? (
        <p>
          {t.withdrawnLine(
            when(grant.revoked_at),
            grant.revoked_by ? who(grant.revoked_by) : t.notRecorded,
            grant.revocation_reason ?? t.notRecorded,
          )}
        </p>
      ) : null}
      {status.activated ? null : (
        <p>{t.switchedOff}</p>
      )}
      <ul>
        <Meter
          name={t.iterations}
          text={
            known
              ? t.iterationsUsed(status.iterations_used ?? 0, envelope.max_iterations)
              : t.iterationsLimit(envelope.max_iterations)
          }
          {...(known ? { value: status.iterations_used, max: envelope.max_iterations } : {})}
        />
        <Meter
          name={t.cost}
          text={t.costLine(
            maxCost === 0 ? t.noBudget : t.costLimit(maxCost, currency),
            known ? t.charged(status.cost_charged, currency) : t.useUnknown,
          )}
          {...(known && maxCost > 0 ? { value: status.cost_charged, max: maxCost } : {})}
        />
        <Meter
          name={t.time}
          text={t.timeLine(when(envelope.mission_deadline), when(status.at))}
          min={Date.parse(grant.recorded_at)}
          max={Date.parse(envelope.mission_deadline)}
          value={Date.parse(status.at)}
        />
        <li>
          <strong>{t.parallel}</strong>: {t.parallelLine(envelope.max_parallel_candidates, status.open_candidates)}
        </li>
        <li>
          <strong>{t.allowedSteps}</strong>:{" "}
          {t.stepsLine(envelope.allowed_effect_classes.map((item) => say(item)).join(", ") || t.noneWord)}
        </li>
      </ul>
      <Tech>
        <p>
          {t.techGrant} <code>{status.state}</code>, {t.techLimits} <Digest value={status.envelope_digest} />
        </p>
      </Tech>
    </>
  );
}

export function AcceptanceChecklist({
  data,
  champion,
  ruledOut,
}: {
  data: Checklist | null;
  champion: string | null;
  ruledOut: boolean;
}) {
  const t = useTexts(cockpitScreenTexts);
  const { when } = useWords();
  const { PART, SUCCESS_CHECK } = useParts();
  const { say } = useMissionWords();
  if (!data) {
    return <p>{t.noSummary}</p>;
  }
  const { specification, pinned, locked, report } = data;
  const missing = champion ? t.notRecordedCell : t.noChampionYet;
  return (
    <>
      <p>
        {pinned ? t.pinnedChecks(specification.version) : t.newestChecks(specification.version, locked)}
      </p>
      {report ? (
        <p>
          {t.championResults(when(report.finishedAt))}{" "}
          {ruledOut ? <RuledOut /> : null}
        </p>
      ) : null}
      <Table
        caption={PART.acceptance_criteria}
        columns={[
          { header: SUCCESS_CHECK, cell: (row) => row.statement },
          {
            header: t.caseResults,
            cell: (row) => {
              const cases = report?.record.cases.filter((item) => item.criterion_id === row.criterion_id) ?? [];
              return cases.length === 0 ? (
                missing
              ) : (
                <ul>
                  {cases.map((item) => (
                    <li key={item.test_id}>
                      {say(item.result)}: <ServerCode value={item.reason} />
                    </li>
                  ))}
                </ul>
              );
            },
          },
        ]}
        rows={specification.acceptance_criteria}
        rowKey={(row) => row.criterion_id}
        emptyText={t.noCheck}
      />
    </>
  );
}
