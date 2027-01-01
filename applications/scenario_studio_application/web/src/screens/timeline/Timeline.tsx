// SCR-17: every transition as the lifecycle record holds it, and the recorded approvals.
import { Digest } from "../../components/Digest";
import { EmptyState } from "../../components/states";
import { Table } from "../../components/Table";
import { listApprovals } from "../shared/approvals";
import { kindWords, label, stateWords, when, who, words } from "../shared/words";
import { ServerCode } from "../shared/ServerCode";
import { listArtifacts, ofKind, type Scope } from "../shared/api";
import { useLoad, useScope } from "../shared/hooks";
import { Code, Load, ScreenFrame, Tech } from "../shared/parts";
import { EvidenceLinks, OpenRecord } from "../shared/record";

async function readTimeline(scope: Scope) {
  if (ofKind(await listArtifacts(scope), "lifecycle").length === 0) {
    return { events: [], validations: [], approvals: [] };
  }
  const { record } = await scope.client.call(
    "lifecycle_read",
    { schema_version: "sfx.lifecycle_query.v1", workspace_id: scope.workspace, scenario_id: scope.scenarioId },
    { workspace: scope.workspace },
  );
  return {
    events: record.events,
    validations: record.specification_validations,
    approvals: await listApprovals(scope, scope.scenarioId),
  };
}

export function Timeline({ scenarioId }: { scenarioId: string }) {
  const scope = useScope(scenarioId);
  const timeline = useLoad(`timeline ${scope.workspace} ${scenarioId}`, () => readTimeline(scope));
  return (
    <ScreenFrame title="Timeline" scenarioId={scenarioId}>
      <Load state={timeline} label="the timeline">
        {({ events, validations, approvals }) =>
          events.length === 0 ? (
            <EmptyState title="No history yet" />
          ) : (
            <>
              <ol>
                {events.map((event) => (
                  <li key={event.sequence}>
                    <p>
                      <strong>
                        {event.from && event.from !== event.to ? `${stateWords(event.from)} to ${stateWords(event.to)}` : stateWords(event.to)}
                      </strong>{" "}
                      ({words(event.event_kind).toLowerCase()}, {words(event.intervention_class).toLowerCase()})
                    </p>
                    <p>
                      {when(event.created_at)}, by {who(event.actor)}
                      {event.reason ? (
                        <>
                          : <ServerCode value={event.reason} />
                        </>
                      ) : null}
                    </p>
                    <p className="muted">Done through: {event.door ? words(event.door) : "not recorded"}</p>
                    {event.subject_artifact_ref ? (
                      <OpenRecord
                        scenarioId={scenarioId}
                        target={event.subject_artifact_ref}
                        name={`Open the version of step ${event.sequence}`}
                      />
                    ) : null}{" "}
                    <EvidenceLinks scenarioId={scenarioId} of={`step ${event.sequence}`} refs={event.evidence_refs} />
                    <Tech>
                      <p>
                        {event.to}
                        {event.decision_binding_ref ? `, decision ${event.decision_binding_ref}` : ""}
                      </p>
                    </Tech>
                  </li>
                ))}
              </ol>
              <Table
                caption="Approvals"
                rows={approvals}
                rowKey={(row) => row.binding_id}
                emptyText="No approval is recorded."
                columns={[
                  { header: "What", cell: (row) => <Code value={row.approval_kind} /> },
                  { header: "Version", cell: (row) => <>{row.artifact_ref.version} <Digest value={row.artifact_ref.canonical_digest} /></> },
                  { header: "Person", cell: (row) => row.approver.principal_id },
                  { header: "Decided", cell: (row) => when(row.decided_at) },
                  { header: "Reason", cell: (row) => row.reason ?? "not recorded" },
                  { header: "Record", cell: (row) => `${words(row.verdict)}; ${words(row.status)}` },
                ]}
              />
              <Table
                caption="Summary checks, oldest first"
                rows={validations}
                rowKey={(row) => `${row.specification_version}:${row.version}`}
                emptyText="No check is recorded."
                columns={[
                  { header: `${label(kindWords("specification"))} version`, cell: (row) => row.specification_version },
                  { header: "Result", cell: (row) => (row.result === "VALID" ? "Valid" : "Invalid") },
                  { header: "Findings", cell: (row) =>
                    row.findings.map((f) => (
                      <div key={`${f.code} ${f.pointer}`}>
                        <ServerCode value={f.code} />
                        <Tech>
                          <code>{f.code}</code> at <code>{f.pointer}</code>
                        </Tech>
                      </div>
                    )),
                  },
                ]}
              />
            </>
          )
        }
      </Load>
    </ScreenFrame>
  );
}
