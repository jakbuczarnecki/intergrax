// SCR-13: change a rule, which gives a new version from the server, and compare blueprint versions.

import { Digest } from "../../components/Digest";
import { EmptyState } from "../../components/states";
import { Table } from "../../components/Table";
import { label, useWords } from "../shared/words";
import { useTexts } from "../../language/context";
import { improveScreenTexts } from "../../language/catalog/screens/improve";
import { useLoad, useScope } from "../shared/hooks";
import { Code, Load, ScreenFrame } from "../shared/parts";
import { OpenRecord } from "../shared/record";
import { DOCUMENTS, readImprove } from "./reads";
import { Editor } from "./RuleEditor";
import { Compare } from "./Compare";

export function Improve({ scenarioId }: { scenarioId: string }) {
  const scope = useScope(scenarioId);
  const data = useLoad(`improve ${scope.workspace} ${scenarioId}`, () => readImprove(scope));
  const t = useTexts(improveScreenTexts);
  const { kindWords, when, who, words } = useWords();
  return (
    <ScreenFrame title={t.title} scenarioId={scenarioId}>
      <Load state={data} label={t.versionsLoading}>
        {({ spec, interview, sources, versions, approvals }) => (
          <>
            {spec && sources ? (
              <Editor scope={scope} spec={spec} interview={interview} sources={sources} onSaved={data.reload} />
            ) : (
              <EmptyState title={t.noSummary}>
                <p>{t.nothingToImprove}</p>
              </EmptyState>
            )}
            <h2>{t.versions}</h2>
            <Table
              caption={t.versionsCaption}
              rows={versions}
              rowKey={(row) => `${row.artifact_ref.artifact_id}:${row.artifact_ref.version}`}
              emptyText={t.noVersion}
              columns={[
                { header: t.column.document, cell: (row) => label(kindWords(row.kind)) },
                { header: t.column.version, cell: (row) => row.artifact_ref.version },
                { header: t.column.digest, cell: (row) => <Digest value={row.artifact_ref.canonical_digest} /> },
                { header: t.column.author, cell: (row) => who(row.created_by) },
                { header: t.column.time, cell: (row) => when(row.created_at) },
                {
                  header: t.column.approval,
                  cell: (row) => {
                    const found = approvals.filter(
                      (item) => item.artifact_ref.canonical_digest === row.artifact_ref.canonical_digest,
                    );
                    return found.length === 0
                      ? t.noApproval
                      : found.map((item) => (
                          <p key={item.binding_id}>
                            <Code value={item.verdict} text={words(item.verdict)} />, {words(item.status).toLowerCase()}
                          </p>
                        ));
                  },
                },
                {
                  header: t.column.content,
                  cell: (row) => (
                    <OpenRecord
                      scenarioId={scenarioId}
                      target={row.artifact_ref}
                      name={t.document[row.kind].open(row.artifact_ref.version)}
                    />
                  ),
                },
              ]}
            />
            <h2>{t.compareVersions}</h2>
            {DOCUMENTS.map((kind) => {
              const rows = versions.filter((item) => item.kind === kind);
              return (
                <Compare
                  key={kind}
                  scope={scope}
                  kind={kind}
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
