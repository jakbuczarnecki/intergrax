// What the server says about the mission: state, mode, goal, limits and acceptance criteria. Nothing is derived.
import type { ReactNode } from "react";
import { Digest } from "../../components/Digest";
import { StatusChip } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import { when, who } from "../common-c/words";
import { NotAvailable, Tech } from "../shared/parts";
import { missionPhase } from "../shared/words";
import type { Checklist, Grant, GrantStatus, Mission, MissionStatus } from "./requests";
import { GRANT_STATE, MISSION_STATE, say } from "./words";

export function StateBadge({ status }: { status: MissionStatus }) {
  const reason = status.reason ? say(status.reason) : null;
  const interventions = status.interventions ?? [];
  return (
    <>
      <p>
        <StatusChip {...(MISSION_STATE[status.state] ?? { tone: "neutral", label: status.state })} />{" "}
        {status.stop_code ? `${say(status.stop_code)}. ` : null}
        {reason ? <>Recorded reason: {reason}</> : "No reason is recorded."}
      </p>
      {interventions.length > 0 ? (
        <Table
          caption="When the mission was held or ended"
          columns={[
            { header: "State", cell: (row) => MISSION_STATE[row.state]?.label ?? row.state },
            { header: "Since", cell: (row) => `${when(row.raised_at)} by ${row.requested_by}` },
            { header: "Why", cell: (row) => (row.reason_code === row.state ? "No code recorded" : say(row.reason_code)) },
            {
              header: "Until",
              cell: (row) =>
                row.resolved_at ? `${when(row.resolved_at)} by ${row.resolved_by ?? "not recorded"}` : "Still in this state",
            },
          ]}
          rows={interventions}
          rowKey={(row) => String(row.mission_version)}
          emptyText="None."
        />
      ) : null}
      <Tech>
        <p>
          State <code>{status.state}</code>, stop code <code>{status.stop_code ?? "none"}</code>, mission{" "}
          <code>{status.mission_id}</code>
        </p>
      </Tech>
    </>
  );
}

const MODES = [
  ["MANUAL", "A person starts every step."],
  ["ASSISTED", "The system proposes steps and a person starts them."],
  [
    "BOUNDED_AUTONOMOUS",
    "Off in this release: the service does not accept this mode, and no automatic mission step is delivered.",
  ],
] as const;

export function Mode({ mission }: { mission: Mission }) {
  return (
    <>
      <ul>
        {MODES.map(([mode, text]) => (
          <li key={mode} aria-current={mission.execution_mode === mode ? "true" : undefined}>
            <strong>{say(mode)}</strong>{" "}
            {mission.execution_mode === mode ? <StatusChip tone="info" label="This mission" /> : null}{" "}
            {mode === "BOUNDED_AUTONOMOUS" ? <StatusChip tone="neutral" label="Disabled" /> : null} {text}
          </li>
        ))}
      </ul>
      <p className="muted">The mode is set when the mission is created and is not changed here.</p>
      <Tech>
        <p>Decision OD-SEF-04 keeps bounded autonomous work off.</p>
      </Tech>
    </>
  );
}

export function Goal({ mission }: { mission: Mission }) {
  return (
    <>
      <p>
        Phase: {missionPhase(mission)}. Started {when(mission.created_at)}, changed {when(mission.updated_at)}. Design
        version: {mission.blueprint_version ?? "not recorded"}.
      </p>
      {mission.phase === "GOAL_LOCKED" && mission.execution_mode !== "BOUNDED_AUTONOMOUS" ? (
        <p className="muted">
          In this mode the mission stays at "Goal fixed": people decide each step, and the candidate shows how far the
          work is.
        </p>
      ) : null}
      <p>
        Goal of this mission: {mission.goal_digest ? <Digest value={mission.goal_digest} /> : "not recorded"}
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

const NO_USE = "used so far: not recorded, because a step has no measured use";

export function GrantPanel({ data }: { data: { status: GrantStatus; grant: Grant } | null }) {
  if (!data) {
    return (
      <>
        <p>No grant is recorded for this mission, so nothing may run on its own.</p>
        <NotAvailable what="Limits for iterations, cost and time" why="They are part of a grant." />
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
        <StatusChip {...(GRANT_STATE[status.state] ?? { tone: "neutral", label: status.state })} /> Recorded{" "}
        {when(grant.recorded_at)} by {who(grant.recorded_by)}; ends {when(grant.expires_at)}.
      </p>
      {grant.revoked_at ? (
        <p>
          Withdrawn {when(grant.revoked_at)} by {grant.revoked_by ? who(grant.revoked_by) : "not recorded"}. Reason:{" "}
          {grant.revocation_reason ?? "not recorded"}
        </p>
      ) : null}
      {status.activated ? null : (
        <p>The server has autonomous work switched off, so this grant starts nothing, whatever its state.</p>
      )}
      <ul>
        <Meter
          name="Iterations"
          text={known ? `${status.iterations_used} of ${envelope.max_iterations}` : `limit ${envelope.max_iterations}; ${NO_USE}`}
          {...(known ? { value: status.iterations_used, max: envelope.max_iterations } : {})}
        />
        <Meter
          name="Cost"
          text={
            <>
              {maxCost === 0 ? "no paid budget is granted" : `limit ${maxCost} ${currency}`};{" "}
              {known ? `${status.cost_charged} ${currency} counted against it` : NO_USE} (smallest unit of the currency)
            </>
          }
          {...(known && maxCost > 0 ? { value: status.cost_charged, max: maxCost } : {})}
        />
        <Meter
          name="Time"
          text={`mission deadline ${when(envelope.mission_deadline)}; server time ${when(status.at)}`}
          min={Date.parse(grant.recorded_at)}
          max={Date.parse(envelope.mission_deadline)}
          value={Date.parse(status.at)}
        />
        <li>
          <strong>Candidates at the same time</strong>: at most {envelope.max_parallel_candidates}, {status.open_candidates}{" "}
          open
        </li>
        <li>
          <strong>Allowed steps</strong>: {envelope.allowed_effect_classes.map(say).join(", ") || "none"}. Outbound network
          access is denied.
        </li>
      </ul>
      <Tech>
        <p>
          Grant <code>{status.state}</code>, limits <Digest value={status.envelope_digest} />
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
  if (!data) {
    return <p>No specification is recorded, so there are no acceptance criteria.</p>;
  }
  const { specification, pinned, locked, report } = data;
  const missing = champion ? "Not recorded" : "Not recorded: no champion yet";
  return (
    <>
      <p>
        {pinned
          ? `The criteria of specification version ${specification.version}, the goal this mission is locked to.`
          : `The criteria of the newest specification, version ${specification.version}. ${
              locked ? "No stored version has the digest of the mission's goal." : "The mission has not locked a goal."
            }`}
      </p>
      {report ? (
        <p>
          Results of the champion, from the run that finished {when(report.finishedAt)}.{" "}
          {ruledOut ? <StatusChip tone="danger" label="Champion - ruled out" /> : null}
        </p>
      ) : null}
      <Table
        caption="Acceptance criteria"
        columns={[
          { header: "Criterion", cell: (row) => row.statement },
          {
            header: "Result of each recorded case",
            cell: (row) => {
              const cases = report?.record.cases.filter((item) => item.criterion_id === row.criterion_id) ?? [];
              return cases.length === 0 ? (
                missing
              ) : (
                <ul>
                  {cases.map((item) => (
                    <li key={item.test_id}>
                      {say(item.result)}: {item.reason}
                    </li>
                  ))}
                </ul>
              );
            },
          },
        ]}
        rows={specification.acceptance_criteria}
        rowKey={(row) => row.criterion_id}
        emptyText="The specification has no acceptance criteria."
      />
    </>
  );
}
