// SCR-04 Understand: every statement can be confirmed or corrected; each change is a new version.

import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router";
import type { OperationBody } from "../../api/client";
import { stepPath } from "../shared/steps";
import { useDraft } from "../shared/drafts";
import { ActionFeedback, NeedsWorkspace, Load, VersionLine } from "../shared/parts";
import { useAction, type Action, useLatest } from "../shared/hooks";
import { orReload, readLatest, requireCurrent, type Door } from "../shared/reads";
import { useScenario } from "../shared/scenario";
import { interviewState, NewerInterview, readSources, type Sources } from "../shared/statements";
import type { Discovery, Specification } from "../shared/types";
import { useWords } from "../shared/words";
import { editsFor, useFields } from "./fields";
import type { Save } from "./entries";
import { statementKey, Section, type Statement_, type Confirming } from "./Section";
import { Automatic, Unconfirmed } from "./Review";
import { Compose } from "./FirstSummary";
import { understandScreenTexts } from "../../language/catalog/screens/understand";
import { useTexts } from "../../language/context";

export function Understand() {
  const scenario = useScenario();
  const { door, scenarioId, data, reload } = scenario;
  const artifacts = data?.artifacts;
  const load = useCallback(
    async () => {
      const specification = await readLatest<Specification>(door, scenarioId, artifacts ?? [], "specification");
      return {
        specification,
        discovery: await readLatest<Discovery>(door, scenarioId, artifacts ?? [], "discovery"),
        sources: specification
          ? await readSources(door, scenarioId, specification.version, specification.discovery_record_ref)
          : null,
      };
    },
    [door, scenarioId, artifacts],
  );
  const records = useLatest(artifacts ? load : undefined);
  const [saved, setSaved] = useState<Specification>();
  // The name belongs to the first summary only; another person may have written it meanwhile.
  const written = Boolean(saved ?? records.data?.specification);
  const [, , forgetName, named] = useDraft(`slug:${scenarioId}`, "");
  useEffect(() => {
    if (written && named) {
      forgetName();
    }
  }, [written, named, forgetName]);
  const action = useAction();
  const confirmation = useAction();
  const t = useTexts(understandScreenTexts);
  const [target, setTarget] = useState("");
  function confirm(specification: Specification, statement: Statement_) {
    if (confirmation.busy) {
      return;
    }
    setTarget(statementKey(statement));
    confirmation.run(() =>
      orReload(reload, async () => {
        await door.client.call(
          "confirm_statement",
          {
            workspace_id: door.workspace,
            scenario_id: scenarioId,
            version: specification.version,
            list_name: statement.list_name,
            entry_id: statement.entry_id,
          },
          { workspace: door.workspace },
        );
        reload();
        return t.confirmedAsIs;
      }),
    );
  }
  async function store(
    slug: string,
    edits: Record<string, unknown> | null,
    version: number,
    interview: Discovery | null,
  ) {
    const { record } = await door.client.call(
      "store_specification",
      {
        workspace_id: door.workspace,
        scenario_id: scenarioId,
        scenario_slug: slug,
        expected_version: version,
        discovery_version: interview?.version ?? null,
        edits: edits as OperationBody<"store_specification">["edits"],
      },
      { workspace: door.workspace },
    );
    setSaved(record);
    reload();
  }

  return (
    <section className="panel">
      <h1>{t.title}</h1>
      {!door.workspace ? (
        <NeedsWorkspace />
      ) : (
        <Load retry={false} state={scenario} label={t.theScenario}>
          {({ summary }) =>
            summary ? (
              <Load retry={false} state={records} label={t.theSummary}>
                {({ specification: read, discovery, sources }) => {
                  const specification = saved && (!read || saved.version >= read.version) ? saved : read;
                  if (!specification) {
                    return discovery ? (
                      <Compose
                        door={door}
                        discovery={discovery}
                        action={action}
                        save={(slug, onSaved) =>
                          action.run(() =>
                            orReload(reload, async () => {
                              await store(slug, null, 0, discovery);
                              onSaved();
                              return t.written;
                            }),
                          )
                        }
                      />
                    ) : (
                      <p>
                        <Link to={stepPath(scenarioId, "discover")}>{t.interviewFirst}</Link>
                      </p>
                    );
                  }
                  return (
                    <Summary
                      door={door}
                      sources={sources?.version === specification.version ? sources : null}
                      specification={specification}
                      discovery={discovery}
                      action={action}
                      confirming={{ action: confirmation, target, run: (statement) => confirm(specification, statement) }}
                      save={(field, value, done, onSaved) =>
                        action.run(() =>
                          orReload(reload, async () => {
                            await requireCurrent(door, scenarioId, "specification", specification.canonical_digest);
                            const edits = editsFor(specification, field.name, value);
                            await store(specification.scenario_slug, edits, specification.version, discovery);
                            onSaved?.();
                            return done;
                          }),
                        )
                      }
                    />
                  );
                }}
              </Load>
            ) : (
              <p>
                <Link to={stepPath(scenarioId, "describe")}>{t.describeFirst}</Link>
              </p>
            )
          }
        </Load>
      )}
    </section>
  );
}

function Summary({
  door,
  sources,
  specification,
  discovery,
  action,
  save,
  confirming,
}: {
  confirming: Confirming;
  door: Door;
  sources: Sources | null;
  specification: Specification;
  discovery: Discovery | null;
  action: Action;
  save: Save;
}) {
  const interview = interviewState(discovery);
  const t = useTexts(understandScreenTexts);
  const { who } = useWords();
  const FIELDS = useFields();
  return (
    <>
      <VersionLine name={t.recordName} record={specification} />
      <p className="muted">{t.writtenBy(who(specification.created_by))}</p>
      {sources ? (
        <NewerInterview from={specification.discovery_record_ref} written={sources.discovery} current={interview} />
      ) : null}
      <ActionFeedback banner action={action} />
      {FIELDS.map((field) => (
        <Section
          key={field.name}
          door={door}
          field={field}
          specification={specification}
          interview={interview}
          sources={sources}
          save={save}
          confirming={confirming}
        />
      ))}
      <Automatic specification={specification} />
      <Unconfirmed specification={specification} discovery={discovery} sources={sources} />
    </>
  );
}
