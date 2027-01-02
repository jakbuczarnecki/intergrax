// The content of a record: codes in words, and what a person wrote exactly as it was written.
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { Fields } from "./record";
import { shownCodes } from "./testing/codes";

afterEach(cleanup);

describe("the fields of a record", () => {
  it("says the limitations the service wrote in words", () => {
    render(
      <Fields
        value={{
          limitations: [
            "Checks nobody stated a result for: HO-2, TEST_PLAN.",
            "DETERMINISTIC_SCAFFOLD: the package is generated from a template",
          ],
          open_questions: ["[gap:business_rules] Which rules decide the result?"],
          reason: "metric_missing:acceptance_pass_rate_bp",
          rationale: "gap[missing_capability]: nothing was found",
          data_classification: "CLIENT",
        }}
      />,
    );
    expect(shownCodes()).toEqual([]);
    expect(screen.getByText("Which rules decide the result?")).toBeTruthy();
    expect(screen.getByText("Customer data")).toBeTruthy();
  });

  it("keeps what a person wrote, also when it equals a code", () => {
    render(
      <Fields
        value={{
          actors: [{ role: "CLIENT" }],
          known_limitations: ["PLAN"],
          open_questions: ["Which CLIENT data may be used?"],
          reason: "OPEN",
        }}
      />,
    );
    for (const written of ["CLIENT", "PLAN", "Which CLIENT data may be used?", "OPEN"]) {
      expect(screen.getByText(written)).toBeTruthy();
    }
  });
});
