// The register of the customer's scenarios, and the reuse of a connection between them.
import { useState } from "react";
import { useSession } from "../../auth/session";
import { Banner } from "../../components/Banner";
import { Disclosure } from "../../components/Disclosure";
import { EmptyState } from "../../components/states";
import { registerTexts } from "../../language/catalog/screens/register";
import { useTexts } from "../../language/context";
import { useAction, useLoad } from "../shared/hooks";
import { ActionFeedback, Load, NeedsWorkspace } from "../shared/parts";
import type { Door } from "../shared/reads";
import { ScreenIntro } from "../shared/ScreenIntro";
import { useWords } from "../shared/words";
import { namedByUse, readRegister, sourcesFor, type Register, type Source } from "./records";
import { Reuse } from "./Reuse";
import { ScenarioEntry } from "./ScenarioEntry";
import { UseApproval } from "./UseApproval";
import { ServiceSentence } from "../shared/ServiceSentence";

export function RegisterScreen() {
  const t = useTexts(registerTexts);
  const { client, workspace } = useSession();
  return (
    <section aria-label={t.title}>
      <h1>{t.title}</h1>
      <ScreenIntro question={t.question} next={t.next} />
      {workspace ? <Loaded door={{ client, workspace }} /> : <NeedsWorkspace />}
    </section>
  );
}

function Loaded({ door }: { door: Door }) {
  const t = useTexts(registerTexts);
  const action = useAction();
  const [turn, setTurn] = useState(0);
  const register = useLoad(`register:${door.workspace}`, () => readRegister(door), turn);
  const reload = () => setTurn((value) => value + 1);
  return (
    <>
      <ActionFeedback action={action} banner />
      <Load state={register} label={t.theRecords}>
        {(found) => <Entries door={door} found={found} action={action} reload={reload} />}
      </Load>
    </>
  );
}

interface Props {
  door: Door;
  found: Register;
  action: ReturnType<typeof useAction>;
  reload: () => void;
}

function Entries({ door, found, action, reload }: Props) {
  const t = useTexts(registerTexts);
  const { words } = useWords();
  const { client, workspace } = door;

  const ids = [...new Set([...found.scenarios, ...found.gaps].map((item) => item.scenario_id))].sort();

  const recordOwner = (scenarioId: string, ownerId: string, recorded: () => void) =>
    action.run(async () => {
      await client.call(
        "register_declare_owner",
        {
          workspace_id: workspace,
          scenario_id: scenarioId,
          work_item_id: found.workItems[scenarioId] ?? "",
          customer_owner_id: ownerId,
        },
        { workspace },
      );
      recorded();
      reload();
      return t.ownerForm.done;
    });

  const declare = (scenarioId: string, source: Source, operationIds: string[]) =>
    action.run(async () => {
      const named = await namedByUse(door, scenarioId, source);
      if (typeof named === "string") {
        return { blocked: t.reuse[named] };
      }
      const [first, ...rest] = operationIds;
      await client.call(
        "register_declare_use",
        {
          workspace_id: workspace,
          scenario_id: scenarioId,
          work_item_id: found.workItems[scenarioId] ?? "",
          source_scenario_id: source.scenarioId,
          system_id: source.used.system_id,
          operation_ids: [first ?? "", ...rest],
          ...named,
        },
        { workspace },
      );
      reload();
      return t.reuse.done;
    });

  if (ids.length === 0) {
    return (
      <EmptyState title={t.emptyTitle}>
        <p>{t.emptyText}</p>
      </EmptyState>
    );
  }
  return (
    <>
      {found.complete ? null : <Banner tone="warning">{t.incomplete}</Banner>}
      {ids.map((id) => {
        const entry = found.scenarios.find((item) => item.scenario_id === id);
        const gaps = found.gaps.filter((gap) => gap.scenario_id === id);
        return (
          <section key={id} aria-label={id} className="panel">
            <h2>
              <code>{id}</code>
            </h2>
            {entry ? (
              <ScenarioEntry entry={entry} onOwner={(owner, recorded) => recordOwner(id, owner, recorded)} />
            ) : (
              <p>{t.noEntry}</p>
            )}
            {entry?.integrations
              .filter((used) => used.basis === "REUSED" && !used.approved && used.reused_from_scenario_id)
              .map((used) => (
                <UseApproval
                  key={`${used.system_id}|${used.reused_from_scenario_id}`}
                  door={door}
                  scenarioId={id}
                  systemId={used.system_id}
                  sourceScenarioId={used.reused_from_scenario_id ?? ""}
                  onApproved={reload}
                />
              ))}
            {entry ? (
              <Reuse
                scenarioId={id}
                sources={sourcesFor(found.scenarios, id)}
                onDeclare={(source, operations) => declare(id, source, operations)}
              />
            ) : null}
            {gaps.length ? (
              <section aria-label={`${t.gaps} (${id})`}>
                <h3>{t.gaps}</h3>
                <ul>
                  {gaps.map((gap) => (
                    <li key={`${gap.source}|${gap.code}|${gap.detail}`}>
                      {words(gap.source)}: {t.gap}
                      <Disclosure summary={t.gapDetail}>
                        <p>
                          <ServiceSentence message={gap.detail} code={gap.code} source={gap.detail} />
                        </p>
                      </Disclosure>
                    </li>
                  ))}
                </ul>
              </section>
            ) : null}
          </section>
        );
      })}
    </>
  );
}
