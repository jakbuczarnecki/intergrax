// What this scenario uses of the customer's other scenarios. A person declares it for the summary version shown, or
// states that there is nothing; the service checks it and refuses to publish a design without it.
import { Banner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { SelectField } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import { linkTexts } from "../../language/catalog/screens/links";
import { useTexts } from "../../language/context";
import type { Schemas } from "../shared/api";
import { useDraft } from "../shared/drafts";
import { useAction, useLoad, useScope, type Loaded } from "../shared/hooks";
import { ActionFeedback, Load } from "../shared/parts";
import { orReload } from "../shared/reads";
import type { Specification } from "../shared/types";
import { useWords } from "../shared/words";

export type LinksView = Omit<Schemas["LinkDeclarationView"], "next_after_scenario_id">;

/** The declaration and every other scenario of the customer, page by page. */
export function useLinks(scenarioId: string, summary: Specification): Loaded<LinksView> {
  const { client, workspace } = useScope(scenarioId);
  return useLoad(`links ${workspace} ${scenarioId} ${summary.canonical_digest}`, async () => {
    const call = (after: string | null) =>
      client.call(
        "links_read",
        { workspace_id: workspace, scenario_id: scenarioId, after_scenario_id: after, limit: 50 },
        { workspace },
      );
    let { record } = await call(null);
    const view = { ...record, other_scenarios: [...record.other_scenarios] };
    while (record.next_after_scenario_id !== null) {
      ({ record } = await call(record.next_after_scenario_id));
      view.other_scenarios.push(...record.other_scenarios);
    }
    return view;
  });
}

/** Whether the service will refuse a design until the links are declared. */
export const linksNeeded = (view: LinksView | undefined) =>
  view !== undefined && view.other_scenarios.length > 0 && !view.declared_for_current;

export function Links({
  scenarioId,
  summary,
  links,
}: {
  scenarioId: string;
  summary: Specification;
  links: Loaded<LinksView>;
}) {
  const t = useTexts(linkTexts);
  return (
    <Load state={links} label={t.what}>
      {(view) =>
        view.other_scenarios.length || view.declaration ? (
          <Declaration scenarioId={scenarioId} summary={summary} view={view} reload={links.reload} />
        ) : null
      }
    </Load>
  );
}

const key = (scenario: string, output: string) => `${scenario}/${output}`;

function Declaration({
  scenarioId,
  summary,
  view,
  reload,
}: {
  scenarioId: string;
  summary: Specification;
  view: LinksView;
  reload: () => void;
}) {
  const t = useTexts(linkTexts);
  const { words } = useWords();
  const { client, workspace } = useScope(scenarioId);
  const action = useAction();
  const reference = view.specification_ref;
  const before = Object.fromEntries(
    (view.declaration?.uses ?? []).map((use) => [
      key(use.source_scenario_id, use.output_id),
      use.input_id ?? "used",
    ]),
  );
  const [chosen, setChosen] = useDraft<Record<string, string>>(
    `links ${scenarioId} ${summary.canonical_digest}`,
    before,
  );
  const [accepted, setAccepted] = useDraft(`links-accepted:${scenarioId}`, "");
  // A stored declaration keeps what it offered; without one the scenario offers the outputs of its summary.
  const results = new Set(summary.outputs.map((item) => item.output_id));
  const offers: Schemas["OfferedPort"][] = view.declaration
    ? view.declaration.offers.filter((port) => port.kind !== "RESULT" || results.has(port.output_id))
    : summary.outputs.map((item) => ({ output_id: item.output_id, kind: "RESULT", meaning: item.description }));
  const uses: Schemas["ScenarioLink"][] = view.other_scenarios.flatMap((other) =>
    other.offers.flatMap((port) => {
      const value = chosen[key(other.scenario_id, port.output_id)];
      if (!value || (port.kind === "RESULT" && !summary.inputs.some((input) => input.input_id === value))) {
        return [];
      }
      return [{ source_scenario_id: other.scenario_id, ...port, input_id: port.kind === "RESULT" ? value : null }];
    }),
  );
  const version = reference?.version ?? 0;
  const breaks = action.error?.code === "sfx.links.breaks_dependents" || accepted !== "";

  function confirm() {
    void action.run(() =>
      // The service refuses a summary that changed since it was shown; the links are then read again.
      orReload(reload, async () => {
        await client.call(
          "links_confirm",
          {
            workspace_id: workspace,
            scenario_id: scenarioId,
            specification_ref: reference as Schemas["ArtifactVersionRef"],
            offers,
            uses,
            states_no_links: uses.length === 0,
            accepted_dependents: accepted
              .split(",")
              .map((item) => item.trim())
              .filter(Boolean),
          },
          { workspace },
        );
        reload();
        return t.done(version);
      }),
    );
  }

  return (
    <section aria-label={t.title}>
      <h3>{t.title}</h3>
      {reference ? (
        <>
          <p>{t.question}</p>
          {view.declared_for_current ? (
            <Banner tone="ok">{t.declared(version)}</Banner>
          ) : (
            <Banner tone="warning">{t.needed(version)}</Banner>
          )}
          <h4>{t.ownOutputs}</h4>
          {offers.length ? (
            <ul>
              {offers.map((port) => (
                <li key={port.output_id}>{t.offer(port.output_id, words(port.kind), port.meaning)}</li>
              ))}
            </ul>
          ) : (
            <p>{t.noOwnOutputs}</p>
          )}
          <Suggestions
            scenarioId={scenarioId}
            summary={summary}
            chosen={chosen}
            take={(id, value) => setChosen({ ...chosen, [id]: value })}
          />
          {view.other_scenarios.map((other) =>
            other.offers.length ? (
              other.offers.map((port) => {
                const id = key(other.scenario_id, port.output_id);
                return (
                  <SelectField
                    key={id}
                    label={t.use(other.scenario_id, port.output_id)}
                    hint={t.meaning(words(port.kind), port.meaning)}
                    value={chosen[id] ?? ""}
                    options={[
                      ["", t.notUsed] as const,
                      ...(port.kind === "RESULT"
                        ? summary.inputs.map((input) => [input.input_id, t.feeds(input.description)] as const)
                        : [["used", t.used] as const]),
                    ]}
                    onChange={(value) => setChosen({ ...chosen, [id]: value })}
                  />
                );
              })
            ) : (
              <p key={other.scenario_id}>{t.noOffers(other.scenario_id)}</p>
            ),
          )}
          {breaks ? <TextField label={t.dependents} value={accepted} onChange={setAccepted} /> : null}
          <Button authority="L2" onClick={confirm}>
            {uses.length ? t.confirm(version) : t.none(version)}
          </Button>
        </>
      ) : (
        <p>{t.noSummary}</p>
      )}
      <ActionFeedback action={action} />
    </section>
  );
}

/** What the service finds that the scenario could use; taking one only fills the choice a person still declares. */
function Suggestions({
  scenarioId,
  summary,
  chosen,
  take,
}: {
  scenarioId: string;
  summary: Specification;
  chosen: Record<string, string>;
  take: (id: string, value: string) => void;
}) {
  const t = useTexts(linkTexts);
  const { words } = useWords();
  const { client, workspace } = useScope(scenarioId);
  const found = useLoad(`links-proposed ${workspace} ${scenarioId} ${summary.canonical_digest}`, () =>
    client.call("links_propose", { workspace_id: workspace, scenario_id: scenarioId }, { workspace }),
  );
  return (
    <>
      <h4>{t.suggestions}</h4>
      <Load state={found} label={t.theSuggestions}>
        {({ record }) =>
          record.proposals.length ? (
            <ul>
              {record.proposals.map((link) => {
                const id = key(link.source_scenario_id, link.output_id);
                const value = link.input_id ?? "used";
                const input = summary.inputs.find((item) => item.input_id === link.input_id);
                return (
                  <li key={`${id}/${value}`}>
                    {t.suggestion(link.source_scenario_id, link.output_id, words(link.kind), link.meaning)}{" "}
                    {input ? t.feeds(input.description) : null}{" "}
                    {chosen[id] === value ? (
                      <span className="muted">{t.taken}</span>
                    ) : (
                      <Button onClick={() => take(id, value)}>
                        {t.take(link.output_id, link.source_scenario_id)}
                      </Button>
                    )}
                  </li>
                );
              })}
            </ul>
          ) : (
            <p>{t.noSuggestions}</p>
          )
        }
      </Load>
    </>
  );
}
