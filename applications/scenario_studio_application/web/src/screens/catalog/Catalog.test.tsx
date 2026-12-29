import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Schemas } from "../shared/api";
import { digest, installDom, renderSignedIn, store, type Handlers } from "../testHarness";
import { Catalog } from "./Catalog";

installDom();

const scenarios = (ids: string[]) => () => ({
  scenarios: ids.map((scenario_id) => ({ scenario_id })),
  next_after_scenario_id: null,
});

const entry = {
  artifact_id: "sfx:REF-1:catalog-entry",
  title: "Invoice intake",
  summary: "Routes invoices",
  listing_state: "deprecated",
  deprecation: { reason: "Replaced", replacement_package_id: null },
  max_authority_level: "L1",
  package_id: "pkg",
  package_version: "1.0.0",
  package_checksum: digest("a"),
  canonical_digest: digest("b"),
  tags: [],
} as unknown as Schemas["ScenarioCatalogEntry"];

const reads: Handlers = { ...store({}), list_scenarios: scenarios(["REF-1"]) };

describe("Catalog", () => {
  it("shows entries as metadata with their listing state", async () => {
    renderSignedIn(<Catalog />, { ...reads, catalog_list: () => ({ entries: [entry] }) });

    expect(await screen.findByText("Invoice intake")).toBeTruthy();
    expect(screen.getByText("Replaced")).toBeTruthy();
    expect(screen.getByText(/Metadata only/)).toBeTruthy();
  });

  it("says the catalog is empty", async () => {
    renderSignedIn(<Catalog />, { ...reads, catalog_list: () => ({ entries: [] }) });

    expect(await screen.findByRole("heading", { name: "The catalog is empty" })).toBeTruthy();
  });

  it("says why it cannot ask without a scenario", async () => {
    renderSignedIn(<Catalog />, { list_scenarios: scenarios([]) });

    expect(await screen.findByText(/needs one to name the tenant/)).toBeTruthy();
  });
});
