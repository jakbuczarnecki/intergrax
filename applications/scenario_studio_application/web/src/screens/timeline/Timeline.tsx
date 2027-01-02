// SCR-17: every transition as the lifecycle record holds it, and the recorded approvals.
import { Digest } from "../../components/Digest";
import { EmptyState } from "../../components/states";
import { Table } from "../../components/Table";
import { listApprovals } from "../shared/approvals";
import { useWords } from "../shared/words";
import { timelineTexts } from "../../language/catalog/screens/resumeTimeline";
import { useTexts } from "../../language/context";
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
  const t = useTexts(timelineTexts);
  const { stateWords, when, who, words } = useWords();
  return (
    <ScreenFrame title={t.title} scenarioId={scenarioId}>
      <Load state={timeline} label={t.theTimeline}>
        {({ events, validations, approvals }) =>
          events.length === 0 ? (
            <EmptyState title={t.noHistory} />
          ) : (
            <>
              <ol>
                {events.map((event) => (
                  <li key={event.sequence}>
                    <p>
                      <strong>
                        {event.from && event.from !== event.to
                          ? t.transition(stateWords(event.from), stateWords(event.to))
                          : stateWords(event.to)}
                      </strong>{" "}
                      ({words(event.event_kind).toLowerCase()}, {words(event.intervention_class).toLowerCase()})
                    </p>
                    <p>
                      {when(event.created_at)}
                      {t.by(who(event.actor))}
                      {event.reason ? (
                        <>
                          : <ServerCode value={event.reason} />
                        </>
                      ) : null}
                    </p>
                    <p className="muted">{t.doneThrough(event.door ? words(event.door) : t.notRecorded)}</p>
                    {event.subject_artifact_ref ? (
                      <OpenRecord
                        scenarioId={scenarioId}
                        target={event.subject_artifact_ref}
                        name={t.openVersion(event.sequence)}
                      />
                    ) : null}{" "}
                    <EvidenceLinks scenarioId={scenarioId} of={t.stepName(event.sequence)} refs={event.evidence_refs} />
                    <Tech>
                      <p>
                        {event.to}
                        {event.decision_binding_ref ? t.decision(event.decision_binding_ref) : ""}
                      </p>
                    </Tech>
                  </li>
                ))}
              </ol>
              <Table
                caption={t.approvals}
                rows={approvals}
                rowKey={(row) => row.binding_id}
                emptyText={t.noApproval}
                columns={[
                  { header: t.what, cell: (row) => <Code value={row.approval_kind} text={words(row.approval_kind)} /> },
                  { header: t.version, cell: (row) => <>{row.artifact_ref.version} <Digest value={row.artifact_ref.canonical_digest} /></> },
                  { header: t.person, cell: (row) => row.approver.principal_id },
                  { header: t.decided, cell: (row) => when(row.decided_at) },
                  { header: t.reason, cell: (row) => row.reason ?? t.notRecorded },
                  { header: t.record, cell: (row) => `${words(row.verdict)}; ${words(row.status)}` },
                ]}
              />
              <Table
                caption={t.checks}
                rows={validations}
                rowKey={(row) => `${row.specification_version}:${row.version}`}
                emptyText={t.noCheck}
                columns={[
                  { header: t.summaryVersion, cell: (row) => row.specification_version },
                  { header: t.result, cell: (row) => (row.result === "VALID" ? t.valid : t.invalid) },
                  { header: t.findings, cell: (row) =>
                    row.findings.map((f) => (
                      <div key={`${f.code} ${f.pointer}`}>
                        <ServerCode value={f.code} />
                        <Tech>
                          <code>{f.code}</code> {t.at} <code>{f.pointer}</code>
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
