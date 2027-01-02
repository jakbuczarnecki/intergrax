import { shownCodes } from "../shared/testing/codes";
import { screen } from "@testing-library/react";
import { describe, expect, it, afterEach, beforeEach, vi } from "vitest";
import { LanguageProvider } from "../../language/context";
import { digest, installDom, lifecycle, refuse, renderSignedIn, store } from "../testHarness";
import { Timeline } from "./Timeline";

installDom();

const problem = {
  artifact_id: "sfx:REF-1:problem-statement",
  canonical_digest: digest("f"),
  problem_text_untrusted: "<img src=x onerror=alert(1)>",
};

describe("Timeline", () => {
  it("shows each transition and opens the version its evidence names, as text", async () => {
    renderSignedIn(<Timeline scenarioId="REF-1" />, {
      ...store({ "sfx:REF-1:problem-statement": problem }),
      list_versions: (body) => ({
        versions: [
          {
            artifact_ref: {
              schema_id: "p",
              artifact_id: body.artifact_id,
              version: 1,
              canonical_digest: body.artifact_id === problem.artifact_id ? problem.canonical_digest : digest("1"),
            },
            approval_binding_refs: [],
            created_at: "2026-01-02T03:04:05.000000Z",
            created_by: { actor_kind: "HUMAN", principal_id: "anna" },
          },
        ],
        next_after_version: null,
      }),
      lifecycle_read: () => ({
        events: [{ ...lifecycle, evidence_refs: [problem.canonical_digest] }],
        specification_validations: [],
      }),
      list_approvals: () => ({ approvals: [], next_after_binding_id: null }),
    });

    expect(await screen.findByText("Summary recorded to Design recorded")).toBeTruthy();
    expect(screen.getByText(/^2026-01-02 03:04 UTC, by \S+ \(person\)/)).toBeTruthy();
    screen.getByRole("button", { name: "Evidence 1 of 1 for step 4" }).click();

    expect((await screen.findAllByText("<img src=x onerror=alert(1)>")).length).toBeGreaterThan(0);
    expect(document.querySelector("img")).toBeNull();
  });

  it("says in words what a check of the summary found", async () => {
    renderSignedIn(<Timeline scenarioId="REF-1" />, {
      ...store({ "sfx:REF-1:problem-statement": problem }),
      lifecycle_read: () => ({
        events: [lifecycle],
        specification_validations: [
          {
            specification_version: 1,
            version: 1,
            result: "INVALID",
            findings: [{ code: "sfx.spec.no_goal", pointer: "/acceptance_criteria" }],
          },
        ],
      }),
      list_approvals: () => ({ approvals: [], next_after_binding_id: null }),
    });

    expect(await screen.findByText("No goal is stated")).toBeTruthy();
    expect(screen.getByText("sfx.spec.no_goal").closest("details")).toBeTruthy();
    expect(shownCodes()).toEqual([]);
  });

  it("says there is no record", async () => {
    renderSignedIn(<Timeline scenarioId="REF-1" />, { list_artifacts: () => ({ artifacts: [] }) });

    expect(await screen.findByRole("heading", { name: "No history yet" })).toBeTruthy();
  });
});

describe("Timeline in Polish", () => {
  beforeEach(() => {
    vi.spyOn(navigator, "languages", "get").mockReturnValue(["pl-PL"]);
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  const polish = (handlers: Parameters<typeof renderSignedIn>[1]) =>
    renderSignedIn(
      <LanguageProvider>
        <Timeline scenarioId="REF-1" />
      </LanguageProvider>,
      handlers,
    );

  it("shows each transition and the approvals", async () => {
    polish({
      ...store({ "sfx:REF-1:problem-statement": problem }),
      lifecycle_read: () => ({ events: [lifecycle], specification_validations: [] }),
      list_approvals: () => ({ approvals: [], next_after_binding_id: null }),
    });

    expect(await screen.findByRole("heading", { name: "Oś czasu" })).toBeTruthy();
    expect(await screen.findByText("Wykonano przez: niezapisane")).toBeTruthy();
    expect(screen.getByText("Nie ma zapisanego zatwierdzenia.")).toBeTruthy();
    expect(screen.getByText("Nie ma zapisanego sprawdzenia.")).toBeTruthy();
    expect(shownCodes()).toEqual([]);
  });

  it("shows why the history could not be read", async () => {
    polish({
      ...store({ "sfx:REF-1:problem-statement": problem }),
      lifecycle_read: () => refuse("sfx.policy.not_permitted", "You may not read this.", 403),
    });

    expect(await screen.findByText("You may not read this.")).toBeTruthy();
  });
});
