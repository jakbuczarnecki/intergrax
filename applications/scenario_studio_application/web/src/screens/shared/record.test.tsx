// The content of a record: codes in words, and what a person wrote exactly as it was written.
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { Fields } from "./record";
import { shownCodes } from "./testing/codes";
import { specification } from "./testing/host";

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

  it("says where each part of a summary comes from in words, also for the parts a person writes", () => {
    render(<Fields value={{ field_provenance: specification.field_provenance }} />);
    expect(shownCodes()).toEqual([]);
    for (const code of Object.values(specification.field_provenance ?? {})) {
      expect(screen.queryByText(String(code))).toBeNull();
    }
  });

  it("says the code of a failure in words and keeps one it does not know as a technical detail", () => {
    render(<Fields value={{ failure: { code: "sfx.execution.task_failed", detail_code: "sfx.safety.egress.denied" } }} />);
    expect(screen.getByText("The task of the case failed")).toBeTruthy();
    expect(screen.getByText("sfx.safety.egress.denied").closest("details")).toBeTruthy();
  });

  it("keeps a code of two parts as a technical detail", () => {
    const code = "context_budget_exceeded: input_too_large";
    render(<Fields value={{ detail_code: code }} />);
    expect(screen.getByText(code).closest("details")).toBeTruthy();
  });

  it("keeps a short name and the settings of a connection as typed", () => {
    render(<Fields value={{ scenario_slug: "candidate", settings: { mode: "READ" } }} />);
    expect(screen.getByText("candidate")).toBeTruthy();
    expect(screen.getByText("READ")).toBeTruthy();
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
