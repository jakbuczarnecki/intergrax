// The whole opportunity portfolio of a workspace, page by page.
import type { SfxClient } from "../../api/client";
import type { Schemas } from "./api";

export interface Portfolio {
  entries: Schemas["PortfolioEntry"][];
  hypotheses: number;
}

export async function readPortfolio(client: SfxClient, workspace: string): Promise<Portfolio> {
  const entries: Portfolio["entries"] = [];
  let after: string | null = null;
  let hypotheses: number;
  do {
    const { record }: { record: Schemas["OpportunityPageView"] } = await client.call(
      "list_opportunities",
      { workspace_id: workspace, after_id: after, limit: 100 },
      { workspace },
    );
    entries.push(...record.entries);
    hypotheses = record.hypotheses_not_listed;
    after = record.next_after_id;
  } while (after);
  return { entries, hypotheses };
}
