import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Schemas } from "../shared/api";
import { digest, installDom, renderSignedIn, store, type Handlers } from "../testHarness";
import { Catalog } from "./Catalog";
import { shownCodes } from "../shared/testing/codes";

installDom();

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

const reads: Handlers = store({});

describe("Catalog", () => {
  it("shows entries as metadata with their listing state", async () => {
    renderSignedIn(<Catalog />, { ...reads, catalog_list: () => ({ entries: [entry] }) });

    expect(await screen.findByText("Invoice intake")).toBeTruthy();
    expect(screen.getByText("Replaced")).toBeTruthy();
    expect(screen.getByText(/Metadata only/)).toBeTruthy();
  });

  it("asks for retired entries too and shows their state", async () => {
    const retired = { ...entry, listing_state: "retired" as const };
    const calls = renderSignedIn(<Catalog />, { ...reads, catalog_list: () => ({ entries: [retired] }) });

    expect(await screen.findByText("Retired")).toBeTruthy();
    expect(calls.find((call) => call.operation === "catalog_list")?.body.include_retired).toBe(true);
  });

  it("shows the values of an entry without codes", async () => {
    renderSignedIn(<Catalog />, { ...reads, catalog_list: () => ({ entries: [{ ...entry, tags: ["finance"] }] }) });
    await screen.findByText("Invoice intake");

    expect(shownCodes()).toEqual([]);
  });

  it("says the catalog is empty", async () => {
    renderSignedIn(<Catalog />, { ...reads, catalog_list: () => ({ entries: [] }) });

    expect(await screen.findByRole("heading", { name: "The catalog is empty" })).toBeTruthy();
  });

  it("asks without naming a tenant or a digest", async () => {
    const calls = renderSignedIn(<Catalog />, { ...reads, catalog_list: () => ({ entries: [] }) });
    await screen.findByRole("heading", { name: "The catalog is empty" });

    const sent = calls.find((call) => call.operation === "catalog_list")?.body ?? {};
    expect(Object.keys(sent).sort()).toEqual(["include_retired", "schema_version", "tag", "workspace_id"]);
  });
});
