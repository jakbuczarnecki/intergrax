import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LanguageProvider } from "../../language/context";
import { shownCodes } from "../shared/testing/codes";
import { digest, installDom, refuse, renderSignedIn, type Handlers } from "../testHarness";
import { CustomerModel } from "./CustomerModel";

installDom();

const meaning = (text: string) => ({ meaning: text, field_type: "MONEY", units: ["EUR"] });

const disputed = {
  term_id: "invoice.amount",
  definitions: [meaning("Gross amount"), meaning("Net amount")],
  needs: [
    { scenario_id: "alpha", definition_digest: digest("a") },
    { scenario_id: "beta", definition_digest: digest("b") },
  ],
  decision: null,
};

const decided = {
  ...disputed,
  term_id: "invoice.date",
  decision: { definition_digest: digest("a"), reason: "The books use it.", decided_by: { principal_id: "kim" } },
};

const view = (terms: unknown[], version: number | null = 3) => () => ({
  model_ref: version === null ? null : { version },
  terms,
  next_after_term_id: null,
});

function show(handlers: Handlers) {
  return renderSignedIn(
    <LanguageProvider>
      <CustomerModel />
    </LanguageProvider>,
    handlers,
  );
}

describe("customer model", () => {
  it("shows both meanings of a disputed term and says that it cannot decide here", async () => {
    const calls = show({ customer_model_read: view([disputed]) });
    await screen.findByText("Gross amount");
    expect(screen.getByText("Net amount")).toBeDefined();
    expect(screen.getByText("Waits for a decision: neither meaning is used")).toBeDefined();
    expect(screen.getByText(/This screen cannot record that decision/)).toBeDefined();
    expect(shownCodes()).toEqual([]);
    expect(calls.some((call) => call.operation === "customer_model_decide")).toBe(false);
  });

  it("shows who decided and why", async () => {
    show({ customer_model_read: view([decided]) });
    await screen.findByText("The books use it.");
    expect(screen.getByText("Decided by a person")).toBeDefined();
    expect(screen.queryByText(/This screen cannot record/)).toBeNull();
  });

  it("asks for the open conflicts only when the person ticks it", async () => {
    const calls = show({ customer_model_read: view([]) });
    await screen.findByText("Model version 3");
    screen.getByLabelText("Show only the terms still to decide").click();
    await screen.findByText("No term waits for a decision.");
    const asked = calls.filter((call) => call.operation === "customer_model_read").at(-1)?.body;
    expect(asked).toMatchObject({ open_conflicts_only: true });
  });

  it("says when there is no model yet", async () => {
    show({ customer_model_read: view([], null) });
    await screen.findByText("No term yet");
  });

  it("shows the refusal of the service", async () => {
    show({ customer_model_read: () => refuse("sfx.authority.denied", "You may not read this.", 403) });
    await screen.findByText(/You may not read this\./);
  });
});
