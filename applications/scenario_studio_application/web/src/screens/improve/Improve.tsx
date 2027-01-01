// SCR-13: change a rule, which gives a new version from the server, and compare blueprint versions.

import { useState } from "react";
import { Digest } from "../../components/Digest";
import { EmptyState } from "../../components/states";
import { Table } from "../../components/Table";
import { when, words } from "../shared/words";
import { useLoad, useScope } from "../shared/hooks";
import { Code, Load, ScreenFrame } from "../shared/parts";
import { OpenRecord } from "../shared/record";
import { readImprove } from "./reads";
import { Editor } from "./RuleEditor";
import { Compare } from "./Compare";

export function Improve({ scenarioId }: { scenarioId: string }) {
  const scope = useScope(scenarioId);
  const data = useLoad(`improve ${scope.workspace} ${scenarioId}`, () => readImprove(scope));
  const [shown, setShown] = useState<Awaited<ReturnType<typeof readImprove>>>();
  // The editor stays mounted while a reload is under way, so its message is not lost.
  if (data.data && data.data !== shown) {
    setShown(data.data);
  }
  const view = data.data ?? shown;
  return (
    <ScreenFrame title="Improve and versions" scenarioId={scenarioId}>
      <Load state={view && !data.error ? { ...data, data: view, loading: false } : data} label="versions">
        {({ spec, interview, sources, versions, approvals }) => (
          <>
            {spec && sources ? (
              <Editor scope={scope} spec={spec} interview={interview} sources={sources} onSaved={data.reload} />
            ) : (
              <EmptyState title="No specification yet">
                <p>There is nothing to improve before the specification is written.</p>
              </EmptyState>
            )}
            <h2>Versions</h2>
            <Table
              caption="Specification and blueprint versions"
              rows={versions}
              rowKey={(row) => `${row.artifact_ref.artifact_id}:${row.artifact_ref.version}`}
              emptyText="No version yet."
              columns={[
                { header: "Document", cell: (row) => row.document },
                { header: "Version", cell: (row) => row.artifact_ref.version },
                { header: "Digest", cell: (row) => <Digest value={row.artifact_ref.canonical_digest} /> },
                { header: "Author", cell: (row) => `${words(row.created_by.actor_kind)} ${row.created_by.principal_id}` },
                { header: "Time", cell: (row) => when(row.created_at) },
                {
                  header: "Approval",
                  cell: (row) => {
                    const found = approvals.filter(
                      (item) => item.artifact_ref.canonical_digest === row.artifact_ref.canonical_digest,
                    );
                    return found.length === 0
                      ? "No approval recorded"
                      : found.map((item) => (
                          <p key={item.binding_id}>
                            <Code value={item.verdict} />, {words(item.status).toLowerCase()}
                          </p>
                        ));
                  },
                },
                {
                  header: "Content",
                  cell: (row) => (
                    <OpenRecord
                      scenarioId={scenarioId}
                      target={row.artifact_ref}
                      name={`Open ${row.document.toLowerCase()} version ${row.artifact_ref.version}`}
                    />
                  ),
                },
              ]}
            />
            <h2>Compare versions</h2>
            {(["Specification", "Blueprint"] as const).map((document) => {
              const rows = versions.filter((item) => item.document === document);
              return (
                <Compare
                  key={document}
                  scope={scope}
                  name={document.toLowerCase()}
                  artifactId={rows[0]?.artifact_ref.artifact_id}
                  versions={rows.map((item) => item.artifact_ref.version)}
                />
              );
            })}
          </>
        )}
      </Load>
    </ScreenFrame>
  );
}
