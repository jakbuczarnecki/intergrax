// SCR-05 Design: the stored blueprint, read only, as a canvas and as a list of equal content.
import { useCallback } from "react";
import { Link } from "react-router";
import { RadioGroup } from "../../components/RadioGroup";
import { Tech } from "../shared/parts";
import { Banner } from "../../components/Banner";
import { StatusChip } from "../../components/StatusChip";
import { stepPath } from "../shared/steps";
import { useDraft } from "../shared/drafts";
import { NeedsWorkspace, Load, VersionLine } from "../shared/parts";
import { readLatest, readVersion } from "../shared/reads";
import { useScenario } from "../shared/scenario";
import type { Blueprint, Resolution, Specification } from "../shared/types";
import { useLatest } from "../shared/hooks";
import { useWords } from "../shared/words";
import { designScreenTexts } from "../../language/catalog/screens/design";
import { useLanguage, useTexts } from "../../language/context";
import { Compose } from "./Compose";
import { buildModel, type Group } from "./model";
import { useDesignWords } from "../shared/designWords";
import { ServiceSentence } from "../shared/ServiceSentence";

const LANES = ["in", "work", "out", "person"] as const;

function Nodes({ group }: { group: Group }) {
  return group.nodes.length === 0 ? (
    <p className="muted">{group.empty}</p>
  ) : (
    <ul>
      {group.nodes.map((node) => (
        <li key={node.id} className="node">
          <span className="user-text">{node.text}</span>
          {node.note ? (
            <span className="muted">
              {" "}
              ({node.note}
              {node.service ? (
                <>
                  : <ServiceSentence message={node.service} />
                </>
              ) : null}
              )
            </span>
          ) : null}
        </li>
      ))}
    </ul>
  );
}

function Canvas({ model }: { model: Group[] }) {
  const t = useTexts(designScreenTexts);
  return (
    <div className="canvas" role="group" aria-label={t.canvasLabel}>
      {LANES.map((lane) => (
        <section key={lane} className={`lane lane-${lane}`} aria-label={t.lane[lane]}>
          <h2>
            <span aria-hidden="true">{lane === "person" ? "↳ " : lane === "in" ? "" : "→ "}</span>
            {t.lane[lane]}
          </h2>
          {model
            .filter((group) => group.lane === lane)
            .map((group) => (
              <div key={group.key} className="canvas-group">
                <h3>{group.title}</h3>
                <Nodes group={group} />
              </div>
            ))}
        </section>
      ))}
    </div>
  );
}

function List({ model }: { model: Group[] }) {
  return (
    <div>
      {model.map((group) => (
        <section key={group.key} aria-label={group.title}>
          <h2>{group.title}</h2>
          <Nodes group={group} />
        </section>
      ))}
    </div>
  );
}

export function Design() {
  const scenario = useScenario();
  const t = useTexts(designScreenTexts);
  const { language } = useLanguage();
  const { levelWords } = useWords();
  const { effectWords } = useDesignWords();
  const { door, scenarioId, data } = scenario;
  const artifacts = data?.artifacts;
  const [view, setView] = useDraft<"canvas" | "list">(`view:${scenarioId}`, "canvas", { unsaved: false });
  const load = useCallback(async () => {
    const found = artifacts ?? [];
    const blueprint = await readLatest<Blueprint>(door, scenarioId, found, "blueprint");
    const summary = await readLatest<Specification>(door, scenarioId, found, "specification");
    if (!blueprint) {
      return { summary, design: null };
    }
    const spec = blueprint.specification_ref;
    const report = blueprint.resolution_report_ref;
    return {
      summary,
      design: {
        blueprint,
        specification: await readVersion<Specification>(door, scenarioId, spec.artifact_id, spec.version),
        report: await readVersion<Resolution>(door, scenarioId, report.artifact_id, report.version),
        newerSummary: found.find((item) => item.artifact_id === spec.artifact_id && item.latest_version > spec.version),
      },
    };
  }, [door, scenarioId, artifacts]);
  const records = useLatest(artifacts ? load : undefined);

  return (
    <section className="panel">
      <h1>{t.title}</h1>
      {!door.workspace ? (
        <NeedsWorkspace />
      ) : (
        <Load retry={false} state={scenario} label={t.theScenario}>
          {() => (
            <Load retry={false} state={records} label={t.theDesign}>
              {({ summary, design }) => {
                const compose = summary ? (
                  <Compose
                    scenarioId={scenarioId}
                    specification={summary}
                    previous={design}
                    key="compose"
                    onPublished={scenario.reload}
                  />
                ) : null;
                if (!design) {
                  return (
                    <>
                      <p>
                        {t.noDesign} <Link to={stepPath(scenarioId, "understand")}>{t.checkSummary}</Link>
                      </p>
                      {compose}
                    </>
                  );
                }
                const { blueprint, specification, report, newerSummary } = design;
                const model = buildModel(blueprint, specification, report, language);
                return (
                  <>
                    <p>
                      <StatusChip tone="info" label={t.sandbox} />{" "}
                      {levelWords(blueprint.authority_level)}
                    </p>
                    <VersionLine name={t.designName} record={blueprint} />
                    {newerSummary ? (
                      <Banner tone="warning">
                        {t.outOfDate(specification.version, newerSummary.latest_version)}
                      </Banner>
                    ) : null}
                    <p>{t.unresolved(report.unresolved_count)}</p>
                    <RadioGroup
                      className="view-switch"
                      legend={t.view}
                      name="view"
                      value={view}
                      options={[
                        ["canvas", t.canvas],
                        ["list", t.list],
                      ]}
                      onChange={(chosen) => setView(chosen as typeof view)}
                    />
                    {view === "canvas" ? <Canvas model={model} /> : <List model={model} />}
                    <p>
                      {t.toChange} <Link to={stepPath(scenarioId, "understand")}>{t.correctSummary}</Link>
                      {t.first}
                    </p>
                    <Tech>
                      <p>{t.designId(blueprint.artifact_id)}</p>
                      <p>{t.shortName(blueprint.scenario_slug, blueprint.workspace_path)}</p>
                      <VersionLine name={t.summaryUsed} record={specification} />
                      <VersionLine name={t.capabilityReport} record={report} />
                      <p>
                        {t.toolsAllowed(
                          blueprint.tool_allowlist
                            .map((tool) => `${tool.tool_id} (${effectWords(tool.side_effect)})`)
                            .join(", ") || t.none,
                        )}
                      </p>
                      <p>{t.requirementIds(model.flatMap((group) => group.nodes.map((node) => node.id)).join(", "))}</p>
                    </Tech>
                    {compose}
                  </>
                );
              }}
            </Load>
          )}
        </Load>
      )}
    </section>
  );
}
