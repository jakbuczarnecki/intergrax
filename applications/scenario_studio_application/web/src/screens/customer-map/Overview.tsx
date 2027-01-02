// The picture and what is suspended or withdrawn, said in words.
import { Graph, type GraphEdge, type GraphNode } from "../../components/Graph";
import { mapTexts } from "../../language/catalog/screens/customerMap";
import { useTexts } from "../../language/context";
import { useWords } from "../shared/words";
import type { CustomerMap } from "./useCustomerMap";

export function Picture({ map }: { map: CustomerMap }) {
  const t = useTexts(mapTexts);
  const { words } = useWords();
  const versions = new Map<string, string[]>();
  const retired = new Map<string, boolean>();
  for (const item of map.scenarios) {
    const state = item.retired ? words("retired") : item.lifecycle_state ? words(item.lifecycle_state) : t.notStated;
    versions.set(item.scenario_id, [...(versions.get(item.scenario_id) ?? []), state]);
    retired.set(item.scenario_id, (retired.get(item.scenario_id) ?? true) && item.retired);
  }
  const nodes: GraphNode[] = [
    ...[...versions].map(([id, states]) => ({
      id,
      title: id,
      note: states.join(", "),
      dashed: retired.get(id) ?? false,
    })),
    ...map.uncovered_needs.map((need) => ({
      id: need.opportunity_id,
      title: need.opportunity_id,
      note: t.needNote,
      dashed: true,
    })),
  ];
  const edges: GraphEdge[] = [
    ...map.links.map((link) => ({
      from: link.source_scenario_id,
      to: link.user_scenario_id,
      label: link.state === "OK" ? link.output_id : `${link.output_id}: ${words(link.state)}`,
      dashed: link.state !== "OK",
    })),
    ...map.uncovered_needs.flatMap((need) =>
      need.found_by.map((id) => ({ from: id, to: need.opportunity_id, label: t.foundBy, dashed: true })),
    ),
  ];
  return <Graph label={t.picture} nodes={nodes} edges={edges} />;
}

export function Stopped({ map }: { map: CustomerMap }) {
  const t = useTexts(mapTexts);
  const { words } = useWords();
  const lines = [
    ...map.scenarios.flatMap((item) => {
      const version = item.package_version ?? "";
      const out: { key: string; text: string; reason?: string }[] = [];
      if (item.retired) {
        out.push({ key: `r ${item.scenario_id} ${version}`, text: t.retiredScenario(item.scenario_id, version) });
      }
      if (item.listing_state && item.listing_state !== "listed") {
        out.push({
          key: `l ${item.scenario_id} ${version}`,
          text: t.listing(item.scenario_id, version, words(item.listing_state)),
        });
      }
      return out;
    }),
    ...map.links
      .filter((link) => link.state !== "OK")
      .map((link) => ({
        key: `k ${link.user_scenario_id} ${link.source_scenario_id} ${link.output_id}`,
        text: t.brokenLink(link.user_scenario_id, link.source_scenario_id, link.output_id, words(link.state)),
        reason: link.reason,
      })),
  ];
  return (
    <section aria-label={t.stoppedTitle}>
      <h2>{t.stoppedTitle}</h2>
      {lines.length === 0 ? <p className="muted">{t.nothingStopped}</p> : null}
      <ul>
        {lines.map((line) => (
          <li key={line.key}>
            {line.text}
            {"reason" in line && line.reason ? (
              <span className="muted">
                {" "}
                {t.serverReason} {line.reason}
              </span>
            ) : null}
          </li>
        ))}
      </ul>
    </section>
  );
}
