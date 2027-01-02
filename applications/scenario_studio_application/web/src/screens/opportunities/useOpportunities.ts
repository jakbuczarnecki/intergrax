// Reads and changes of the opportunity portfolio. The service decides who may do what; this only sends and reports.
import { useSession } from "../../auth/session";
import type { Schemas } from "../shared/api";
import { useAction, useLoad } from "../shared/hooks";
import { readPortfolio, type Portfolio } from "../shared/portfolio";

export type { Portfolio };

export type Entry = Schemas["PortfolioEntry"];
export type Choice = Schemas["DecideOpportunityCommand"]["choice"];
export type Opening = Omit<Schemas["OpenOpportunityScenarioCommand"], "workspace_id">;

/** The largest loss first, only where every listed amount is in one currency; otherwise the order of the service. */
export function byValue(entries: readonly Entry[]): { rows: Entry[]; ordered: boolean } {
  const currencies = new Set(entries.flatMap((entry) => entry.amounts.map((item) => item.currency)));
  const ordered = currencies.size === 1 && entries.every((entry) => entry.amounts.length === 1);
  const value = (entry: Entry) => Number(entry.amounts[0]?.amount ?? 0);
  return { rows: ordered ? [...entries].sort((a, b) => value(b) - value(a)) : [...entries], ordered };
}

export function useOpportunities() {
  const { client, workspace } = useSession();
  const portfolio = useLoad(`opportunities ${workspace}`, () => readPortfolio(client, workspace));
  const action = useAction();

  return {
    portfolio,
    action,
    decide: (opportunityId: string, choice: Choice, reason: string, done: string, recorded: () => void) =>
      action.run(async () => {
        await client.call(
          "decide_opportunity",
          { workspace_id: workspace, opportunity_id: opportunityId, choice, reason },
          { workspace },
        );
        recorded();
        portfolio.reload();
        return done;
      }),
    open: (order: Opening, done: (scenarioId: string) => string, opened: () => void) =>
      action.run(async () => {
        const { record } = await client.call(
          "open_opportunity_scenario",
          { workspace_id: workspace, ...order },
          { workspace },
        );
        opened();
        portfolio.reload();
        return done(record.scenario_id);
      }),
  };
}

export type Opportunities = ReturnType<typeof useOpportunities>;
