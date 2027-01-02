import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LanguageProvider } from "../../language/context";
import { click, installDom, renderSignedIn, type } from "../testHarness";
import { OpenScenarioForm, type Opening } from "./OpenScenarioForm";

installDom();

describe("OpenScenarioForm", () => {
  it("hands over what a person stated and nothing before it is complete", async () => {
    const sent: Opening[] = [];
    renderSignedIn(
      <LanguageProvider>
        <OpenScenarioForm opportunityId="opp-1" open={(order) => sent.push(order)} />
      </LanguageProvider>,
      {},
    );
    const button = await screen.findByRole("button", { name: /^Open the scenario/ });
    click(/^Open the scenario/);
    expect(sent).toEqual([]);
    expect(button.getAttribute("aria-disabled")).toBe("true");
    type("Business domain", " finance ");
    type("Business objective", "Check invoices");
    click(/^Open the scenario/);
    expect(sent).toEqual([
      {
        opportunity_id: "opp-1",
        language: "en",
        domain: "finance",
        business_objective: "Check invoices",
        data_classification: "INTERNAL",
      },
    ]);
  });
});
