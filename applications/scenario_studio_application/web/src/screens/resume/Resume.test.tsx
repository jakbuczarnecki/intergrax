import { cleanup, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { open, Refusal, scenarioHost, serve, type Handlers } from "../shared/testing/host";

const NOT_SAVED = () => new Refusal(404, "sfx.persistence.not_found", "no session");

function resume(extra: Handlers) {
  serve(scenarioHost(undefined, extra));
  open("/scenarios/inv");
}

describe("Resume in Polish", () => {
  beforeEach(() => {
    vi.spyOn(navigator, "languages", "get").mockReturnValue(["pl-PL"]);
  });
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("shows where the scenario stands and opens each step", async () => {
    resume({ resume_session: NOT_SAVED });

    expect(await screen.findByRole("heading", { name: "Wznowienie scenariusza" })).toBeTruthy();
    expect(await screen.findByText(/^Dla tego scenariusza nie zapisano sesji\./)).toBeTruthy();
    expect(screen.getByRole("link", { name: "Otwórz: Projekt" }).getAttribute("href")).toBe("/scenarios/inv/design");
  });

  it("shows why the saved session could not be read", async () => {
    resume({ resume_session: () => new Refusal(403, "sfx.policy.not_permitted", "You may not read this.") });

    expect(await screen.findByText("You may not read this.")).toBeTruthy();
  });
});
