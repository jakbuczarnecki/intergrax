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
import { levelWords } from "../shared/words";
import { Compose } from "./Compose";
import { buildModel, type Group } from "./model";
import { effectWords } from "../shared/designWords";

const LANES = [
  ["in", "Comes in"],
  ["work", "Is processed"],
  ["out", "Comes out"],
  ["person", "Goes to a person"],
] as const;

function Nodes({ group }: { group: Group }) {
  return group.nodes.length === 0 ? (
    <p className="muted">{group.empty}</p>
  ) : (
    <ul>
      {group.nodes.map((node) => (
        <li key={node.id} className="node">
          <span className="user-text">{node.text}</span>
          {node.note ? <span className="muted"> ({node.note})</span> : null}
        </li>
      ))}
    </ul>
  );
}

function Canvas({ model }: { model: Group[] }) {
  return (
    <div className="canvas" role="group" aria-label="Design canvas">
      {LANES.map(([lane, label]) => (
        <section key={lane} className={`lane lane-${lane}`} aria-label={label}>
          <h2>
            <span aria-hidden="true">{lane === "person" ? "↳ " : lane === "in" ? "" : "→ "}</span>
            {label}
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
      <h1>Design</h1>
      {!door.workspace ? (
        <NeedsWorkspace />
      ) : (
        <Load retry={false} state={scenario} label="the scenario">
          {() => (
            <Load retry={false} state={records} label="the design">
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
                        There is no design yet. A design is composed from the summary and from what you say about which
                        platform parts meet each need. <Link to={stepPath(scenarioId, "understand")}>Check the summary</Link>
                      </p>
                      {compose}
                    </>
                  );
                }
                const { blueprint, specification, report, newerSummary } = design;
                const model = buildModel(blueprint, specification, report);
                return (
                  <>
                    <p>
                      <StatusChip tone="info" label="Sandbox (LAB) design" />{" "}
                      {levelWords(blueprint.authority_level)}
                    </p>
                    <VersionLine name="Design" record={blueprint} />
                    {newerSummary ? (
                      <Banner tone="warning">
                        This design was made from summary version {specification.version}. The summary is now version{" "}
                        {newerSummary.latest_version}, so this design is out of date.
                      </Banner>
                    ) : null}
                    <p>
                      Requirements without a platform part: {report.unresolved_count} unresolved, as the capability report
                      says. The design does not record which step raises each exception.
                    </p>
                    <RadioGroup
                      className="view-switch"
                      legend="View"
                      name="view"
                      value={view}
                      options={[
                        ["canvas", "Canvas"],
                        ["list", "List"],
                      ]}
                      onChange={(chosen) => setView(chosen as typeof view)}
                    />
                    {view === "canvas" ? <Canvas model={model} /> : <List model={model} />}
                    <p>
                      To change the design, publish a new version below. If the need itself is wrong,{" "}
                      <Link to={stepPath(scenarioId, "understand")}>correct the summary</Link> first.
                    </p>
                    <Tech>
                      <p>Design ID {blueprint.artifact_id}</p>
                      <p>Short name {blueprint.scenario_slug}; workspace path {blueprint.workspace_path}</p>
                      <VersionLine name="Summary used" record={specification} />
                      <VersionLine name="Capability report" record={report} />
                      <p>
                        Tools allowed:{" "}
                        {blueprint.tool_allowlist
                          .map((tool) => `${tool.tool_id} (${effectWords(tool.side_effect)})`)
                          .join(", ") || "none"}
                      </p>
                      <p>Requirement IDs: {model.flatMap((group) => group.nodes.map((node) => node.id)).join(", ")}</p>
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
