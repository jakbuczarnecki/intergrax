// SCR-17: every transition as the lifecycle record holds it, and the recorded approvals.
import { Digest } from "../../components/Digest";
import { EmptyState } from "../../components/states";
import { Table } from "../../components/Table";
import { lifecycleHead, seal, type Scope } from "../shared/api";
import { useLoad, useScope } from "../shared/hooks";
import { Code, Load, NotAvailable, ScreenFrame, Tech } from "../shared/parts";
import { EvidenceLinks, OpenRecord } from "../shared/record";
import { words } from "../shared/words";
import { listApprovals } from "../improve/Improve";

async function readTimeline(scope: Scope) {
  const head = await lifecycleHead(scope);
  if (!head) {
    return { events: [], validations: [], approvals: [] };
  }
  const query = await seal({
    schema_version: "sfx.lifecycle_query.v1" as const,
    tenant_id: head.tenant_id,
    workspace_id: scope.workspace,
    scenario_id: scope.scenarioId,
  });
  const { record } = await scope.client.call("lifecycle_read", query, { workspace: scope.workspace });
  return {
    events: record.events,
    validations: record.specification_validations,
    approvals: await listApprovals(scope),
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
            <EmptyState title="No lifecycle record yet" />
          ) : (
            <>
              <ol>
                {events.map((event) => (
                  <li key={event.sequence}>
                    <p>
                      <strong>
                        {event.from && event.from !== event.to ? `${words(event.from)} to ${words(event.to)}` : words(event.to)}
                      </strong>{" "}
                      ({words(event.event_kind).toLowerCase()}, {words(event.intervention_class).toLowerCase()})
                    </p>
                    <p>
                      {event.created_at}, by {words(event.actor.actor_kind).toLowerCase()} {event.actor.principal_id}
                      {event.reason ? `: ${event.reason}` : ""}
                    </p>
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
              <NotAvailable what="The door (Studio, IDE, command line) of each step" why="The lifecycle record has no such field." />
              <Table
                caption="Approvals"
                rows={approvals}
                rowKey={(row) => row.binding_id}
                emptyText="No approval is recorded."
                columns={[
                  { header: "What", cell: (row) => <Code value={row.approval_kind} /> },
                  { header: "Version", cell: (row) => <>{row.artifact_ref.version} <Digest value={row.artifact_ref.canonical_digest} /></> },
                  { header: "Person", cell: (row) => row.approver.principal_id },
                  { header: "Decided", cell: (row) => row.decided_at },
                  { header: "Reason", cell: (row) => row.reason ?? "not recorded" },
                  { header: "Record", cell: (row) => `${words(row.verdict)}; ${words(row.status)}` },
                ]}
              />
              <Table
                caption="Specification checks, oldest first"
                rows={validations}
                rowKey={(row) => `${row.specification_version}:${row.version}`}
                emptyText="No check is recorded."
                columns={[
                  { header: "Specification version", cell: (row) => row.specification_version },
                  { header: "Result", cell: (row) => (row.result === "VALID" ? "Valid" : "Invalid") },
                  { header: "Findings", cell: (row) => row.findings.map((f) => `${f.code} ${f.pointer}`).join(", ") },
                ]}
              />
            </>
          )
        }
      </Load>
    </ScreenFrame>
  );
}
