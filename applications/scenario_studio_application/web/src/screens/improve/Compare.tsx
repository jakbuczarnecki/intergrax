import { useState } from "react";
import { SelectField } from "../../components/SelectField";
import { Button } from "../../components/Button";
import { Table } from "../../components/Table";
import { type Schemas, type Scope } from "../shared/api";
import { label, words } from "../shared/words";
import { useAction } from "../shared/hooks";
import { ActionFeedback } from "../shared/parts";
import { Fields } from "../shared/record";

/** The stored text of one side; the server sends a statement of a specification as JSON. */
function Side({ text }: { text: string | null }) {
  if (text === null) {
    return <>not there</>;
  }
  let value: unknown = text;
  try {
    value = JSON.parse(text);
  } catch {
    // Plain text is shown as it is.
  }
  return (
    <div className="user-text">
      <Fields value={value} />
    </div>
  );
}

export function Compare({
  scope,
  name,
  artifactId,
  versions,
}: {
  scope: Scope;
  /** "specification" or "blueprint". */
  name: string;
  artifactId: string | undefined;
  versions: number[];
}) {
  const [from, setFrom] = useState<number>();
  const [to, setTo] = useState<number>();
  const [diff, setDiff] = useState<Schemas["VersionComparisonView"]>();
  const action = useAction();
  const first = from ?? versions.at(-2);
  const second = to ?? versions.at(-1);
  const picker = (label: string, value: number | undefined, set: (value: number) => void) => (
    <SelectField
      label={label}
      value={value === undefined ? undefined : String(value)}
      options={versions.map((version) => [String(version), `Version ${version}`] as const)}
      onChange={(chosen) => {
        set(Number(chosen));
        setDiff(undefined);
      }}
    />
  );
  if (versions.length < 2 || !artifactId) {
    return <p>There is only one {name} version or none, so there is nothing to compare.</p>;
  }
  return (
    <div>
      {picker(`From ${name}`, first, setFrom)}
      {picker(`To ${name}`, second, setTo)}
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
            return "Comparison shown below.";
          })
        }
      >
        Compare the {name} versions
      </Button>
      <ActionFeedback action={action} />
      {diff ? (
        <>
          <Table
            caption={`Changes of the ${name} from version ${diff.from_ref.version} to version ${diff.to_ref.version}`}
            rows={diff.changes}
            rowKey={(row) => `${row.section}:${row.key}`}
            emptyText="The server reports no change."
            columns={[
              { header: "Part", cell: (row) => label(row.section) },
              { header: "Change", cell: (row) => words(row.change) },
              { header: "Before", cell: (row) => <Side text={row.before} /> },
              { header: "After", cell: (row) => <Side text={row.after} /> },
              {
                header: "Test cases affected",
                cell: (row) =>
                  row.test_ids.length === 0 ? "no test case is linked" : row.test_ids.map((id) => <p key={id}>{id}</p>),
              },
              {
                header: "Code",
                cell: (row) => (
                  <>
                    <code>{row.key}</code>
                    {row.binding_ids.map((id) => (
                      <p key={id}>
                        carried out by <code>{id}</code>
                      </p>
                    ))}
                  </>
                ),
              },
            ]}
          />
          <p className="muted">
            Only the parts that changed are listed. Test cases are written after an approval, so a new version can have
            none yet.
          </p>
        </>
      ) : null}
    </div>
  );
}
