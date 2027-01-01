// The common states of every screen of package D: loading, refused and not permitted reads.
import { screen } from "@testing-library/react";
import type { ComponentType } from "react";
import { describe, expect, it } from "vitest";
import { Catalog } from "./catalog/Catalog";
import { STEP_SCREENS_D } from "../shell/screensD";
import { Dossier } from "./dossier/Dossier";
import { Timeline } from "./timeline/Timeline";
import { installDom, NEVER, notPermitted, refuse, renderSignedIn, type Handlers } from "./testHarness";

installDom();

type View = ComponentType<{ scenarioId: string }>;

const READING = [
  ["Build", STEP_SCREENS_D.build as View, "list_artifacts"],
  ["Sandbox tests", STEP_SCREENS_D.test as View, "list_artifacts"],
  ["Improve and versions", STEP_SCREENS_D.improve as View, "list_artifacts"],
  ["Qualification and dossier", Dossier, "list_artifacts"],
  ["Timeline", Timeline, "list_artifacts"],
  ["Catalog", Catalog, "catalog_list"],
] as const;

describe.each(READING)("%s", (_name, Screen, read) => {
  it("shows that it is loading", async () => {
    renderSignedIn(<Screen scenarioId="REF-1" />, { [read]: () => NEVER } as Handlers);

    expect((await screen.findAllByRole("status")).some((node) => node.textContent?.includes("Loading"))).toBe(true);
  });

  it("shows the refusal of the server with its code", async () => {
    renderSignedIn(<Screen scenarioId="REF-1" />, {
      [read]: () => refuse("sfx.persistence.unavailable", "The store is not available.", 503),
    } as Handlers);

    expect((await screen.findAllByText("The store is not available.")).length).toBeGreaterThan(0);
    expect(screen.getAllByText("sfx.persistence.unavailable").length).toBeGreaterThan(0);
  });

  it("says when the account may not read", async () => {
    renderSignedIn(<Screen scenarioId="REF-1" />, { [read]: notPermitted } as Handlers);

    expect((await screen.findAllByText(/Your account may not do this/)).length).toBeGreaterThan(0);
  });
});
