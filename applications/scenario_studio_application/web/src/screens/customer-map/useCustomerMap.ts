// Reads the customer map, page after page. Nothing is computed here: the pages are put together as they came.
import type { SfxClient } from "../../api/client";
import { mapTexts } from "../../language/catalog/screens/customerMap";
import type { Schemas } from "../shared/api";
import { ScreenError } from "../shared/screenError";

export type Page = Schemas["CustomerMapPageView"];
export type CustomerMap = Omit<Page, "schema_version" | "map_digest" | "next_after_scenario_id">;
export type Scenario = Schemas["RegisteredScenario"];
export type Link = Schemas["MapLink"];
export type Result = Schemas["MapResult"];

export async function readMap(client: SfxClient, workspace: string): Promise<CustomerMap> {
  const call = (after: string | null) =>
    client.call("read_customer_map", { workspace_id: workspace, after_scenario_id: after, limit: 50 }, { workspace });
  let { record } = await call(null);
  const digest = record.map_digest;
  const map: CustomerMap = {
    complete: record.complete,
    scenarios: [...record.scenarios],
    links: [...record.links],
    results: [...record.results],
    uncovered_needs: record.uncovered_needs,
    terms: record.terms,
    gaps: record.gaps,
  };
  while (record.next_after_scenario_id) {
    ({ record } = await call(record.next_after_scenario_id));
    if (record.map_digest !== digest) {
      throw new ScreenError("client.stale_version", (language) => mapTexts[language].changedWhileRead, 409);
    }
    map.scenarios.push(...record.scenarios);
    map.links.push(...record.links);
    map.results.push(...record.results);
  }
  return map;
}

export const amountsText = (amounts: readonly Schemas["Amount"][]) =>
  amounts.map((item) => `${item.currency} ${item.amount}`).join(", ");
