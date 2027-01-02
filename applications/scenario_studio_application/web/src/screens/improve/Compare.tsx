import { useState } from "react";
import { SelectField } from "../../components/SelectField";
import { Button } from "../../components/Button";
import { Table } from "../../components/Table";
import { type Schemas, type Scope } from "../shared/api";
import { ChangedPart, Side } from "../shared/changes";
import { useWords } from "../shared/words";
import { useTexts } from "../../language/context";
import { improveScreenTexts } from "../../language/catalog/screens/improve";
import type { DOCUMENTS } from "./reads";
import { useAction } from "../shared/hooks";
import { ActionFeedback } from "../shared/parts";

export function Compare({
  scope,
  kind,
  artifactId,
  versions,
}: {
  scope: Scope;
  kind: (typeof DOCUMENTS)[number];
  artifactId: string | undefined;
  versions: number[];
}) {
  const [from, setFrom] = useState<number>();
  const [to, setTo] = useState<number>();
  const [diff, setDiff] = useState<Schemas["VersionComparisonView"]>();
  const action = useAction();
  const t = useTexts(improveScreenTexts);
  const { words } = useWords();
  const texts = t.document[kind];
  const first = from ?? versions.at(-2);
  const second = to ?? versions.at(-1);
  const picker = (label: string, value: number | undefined, set: (value: number) => void) => (
    <SelectField
      label={label}
      value={value === undefined ? undefined : String(value)}
      options={versions.map((version) => [String(version), t.versionOption(version)] as const)}
      onChange={(chosen) => {
        set(Number(chosen));
        setDiff(undefined);
      }}
    />
  );
  if (versions.length < 2 || !artifactId) {
    return <p>{texts.onlyOne}</p>;
  }
  return (
    <div>
      {picker(texts.from, first, setFrom)}
      {picker(texts.to, second, setTo)}
      <Button
        onClick={() =>
          action.run(async () => {
            const { record } = await scope.client.call(
              "compare_versions",
              {
                workspace_id: scope.workspace,
                scenario_id: scope.scenarioId,
                artifact_id: artifactId,
                from_version: first as number,
                to_version: second as number,
              },
              { workspace: scope.workspace },
            );
            setDiff(record);
            return t.comparisonShown;
          })
        }
      >
        {texts.compare}
      </Button>
      <ActionFeedback action={action} />
      {diff ? (
        <>
          <Table
            caption={texts.changes(diff.from_ref.version, diff.to_ref.version)}
            rows={diff.changes}
            rowKey={(row) => `${row.section}:${row.key}`}
            emptyText={t.noChange}
            columns={[
              { header: t.changeColumn.part, cell: (row) => <ChangedPart change={row} /> },
              { header: t.changeColumn.change, cell: (row) => words(row.change) },
              { header: t.changeColumn.before, cell: (row) => <Side text={row.before} name={row.key} /> },
              { header: t.changeColumn.after, cell: (row) => <Side text={row.after} name={row.key} /> },
              {
                header: t.changeColumn.tests,
                cell: (row) =>
                  row.test_ids.length === 0 ? t.noTest : row.test_ids.map((id) => <p key={id}>{id}</p>),
              },
              {
                header: t.changeColumn.code,
                cell: (row) => (
                  <>
                    <code>{row.key}</code>
                    {row.binding_ids.map((id) => (
                      <p key={id}>
                        {t.carriedOutBy} <code>{id}</code>
                      </p>
                    ))}
                  </>
                ),
              },
            ]}
          />
          <p className="muted">{t.onlyChanged}</p>
        </>
      ) : null}
    </div>
  );
}
