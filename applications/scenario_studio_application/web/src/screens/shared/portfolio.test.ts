import { describe, expect, it } from "vitest";
import type { SfxClient } from "../../api/client";
import { readPortfolio } from "./portfolio";

describe("readPortfolio", () => {
  it("reads every page and keeps what is not listed", async () => {
    const asked: unknown[] = [];
    const pages = [
      { entries: [{ opportunity_id: "a" }], hypotheses_not_listed: 3, next_after_id: "a" },
      { entries: [{ opportunity_id: "b" }], hypotheses_not_listed: 3, next_after_id: null },
    ];
    const client = {
      call: async (_operation: string, body: unknown) => {
        asked.push(body);
        return { record: pages[asked.length - 1] };
      },
    } as unknown as SfxClient;

    const portfolio = await readPortfolio(client, "ws-1");

    expect(portfolio.entries.map((entry) => entry.opportunity_id)).toEqual(["a", "b"]);
    expect(portfolio.hypotheses).toBe(3);
    expect(asked[1]).toMatchObject({ workspace_id: "ws-1", after_id: "a" });
  });
});
