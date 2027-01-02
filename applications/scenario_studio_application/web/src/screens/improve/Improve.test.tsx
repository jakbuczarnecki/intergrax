import { screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LanguageProvider } from "../../language/context";
import type { Schemas } from "../shared/api";
import {
  click,
  digest,
  installDom,
  notPermitted,
  renderSignedIn,
  preview,
  specification,
  store,
  type,
  type Handlers,
} from "../testHarness";
import { Improve } from "./Improve";

installDom();

function handlers(current: () => Schemas["BusinessScenarioSpecification"]): Handlers {
  const reads = store({ "sfx:REF-1:specification": null });
  return {
    ...reads,
    read_version: (body) => (body.artifact_id === "sfx:REF-1:specification" ? current() : reads.read_version?.(body)),
    list_versions: () => ({
      versions: [
        {
          artifact_ref: {
            schema_id: "s",
            artifact_id: "sfx:REF-1:specification",
            version: 1,
            canonical_digest: digest("2"),
          },
          approval_binding_refs: [],
          created_at: "2026-01-02T03:04:05.000000Z",
          created_by: { actor_kind: "HUMAN", principal_id: "anna" },
        },
      ],
      next_after_version: null,
    }),
    list_approvals: () => ({ approvals: [], next_after_binding_id: null }),
  };
}

const RULE = "Rule R1";

describe("Improve and versions", () => {
  it("names the provenance as recorded", async () => {
    renderSignedIn(
      <Improve scenarioId="REF-1" />,
      handlers(() => specification()),
    );

    await screen.findByLabelText(RULE);

    expect(screen.getByText("Entered by a person")).toBeTruthy();
    expect(screen.getByText("Not confirmed by a person")).toBeTruthy();
    expect(screen.getByText(/The original answer is not recorded/)).toBeTruthy();
    expect(screen.getByText("No approval recorded")).toBeTruthy();
  });

  it("shows the time of a version as a person reads it, not as it is stored", async () => {
    renderSignedIn(
      <Improve scenarioId="REF-1" />,
      handlers(() => specification()),
    );

    expect((await screen.findAllByText("2026-01-02 03:04 UTC")).length).toBeGreaterThan(0);
    expect(document.body.textContent).not.toContain("2026-01-02T03:04:05");
  });

  it("says there is no specification", async () => {
    renderSignedIn(<Improve scenarioId="REF-1" />, {
      ...store({}),
      list_approvals: () => ({ approvals: [], next_after_binding_id: null }),
    });

    expect(await screen.findByRole("heading", { name: "No summary yet" })).toBeTruthy();
  });

  it("saves a new version and keeps earlier manual edits", async () => {
    let current = specification();
    const calls = renderSignedIn(<Improve scenarioId="REF-1" />, {
      ...handlers(() => current),
      store_specification: () => {
        current = specification({
          version: 2,
          canonical_digest: digest("b"),
          business_rules: [{ rule_id: "R1", statement: "Over 3000 goes to a person", deterministic: true }],
        });
        return current;
      },
    });
    await screen.findByLabelText(RULE);

    type(RULE, "Over 3000 goes to a person");
    click("Save as a new version");

    expect(await screen.findByText("Saved as summary version 2.")).toBeTruthy();
    expect(screen.getByText(/The earlier approval does not cover it/)).toBeTruthy();
    expect(screen.getByText(/"Over 5000 goes to a person" became "Over 3000 goes to a person"/)).toBeTruthy();
    expect(calls.find((call) => call.operation === "store_specification")?.body["edits"]).toEqual({
      objective: "Route invoices",
      business_rules: [{ rule_id: "R1", statement: "Over 3000 goes to a person", deterministic: true }],
    });
  });

  it("does not save over a version changed elsewhere and keeps the input", async () => {
    let current = specification();
    const calls = renderSignedIn(
      <Improve scenarioId="REF-1" />,
      handlers(() => current),
    );
    await screen.findByLabelText(RULE);
    type(RULE, "Over 3000 goes to a person");
    current = specification({ version: 2, canonical_digest: digest("c") });

    click("Save as a new version");

    expect(await screen.findByText(/Not saved: the summary changed elsewhere/)).toBeTruthy();
    expect(screen.getByDisplayValue("Over 3000 goes to a person")).toBeTruthy();
    expect(calls.some((call) => call.operation === "store_specification")).toBe(false);
  });

  it("saves the kept input on top of the newer version after the person decided so", async () => {
    let current = specification();
    const calls = renderSignedIn(<Improve scenarioId="REF-1" />, {
      ...handlers(() => current),
      store_specification: () => specification({ version: 3, canonical_digest: digest("d") }),
    });
    await screen.findByLabelText(RULE);
    type(RULE, "Over 3000 goes to a person");
    current = specification({
      version: 2,
      canonical_digest: digest("c"),
      business_rules: [
        { rule_id: "R1", statement: "Over 4000 goes to a person", deterministic: true },
        { rule_id: "R2", statement: "No tax number, no payment", deterministic: true },
      ],
    });
    type("Cases per day", "200");
    click("Save as a new version");
    await screen.findByText(/Saving is blocked/);

    click("Keep my input and use the newer version");
    expect(screen.queryByText(/Saving is blocked/)).toBeNull();
    expect(screen.getByText(/Rule R1 \(the newer version says: Over 4000 goes to a person\)/)).toBeTruthy();
    click("Save as a new version");

    expect(await screen.findByText("Saved as summary version 3.")).toBeTruthy();
    const sent = calls.find((call) => call.operation === "store_specification")?.body;
    expect(sent?.["expected_version"]).toBe(2);
    expect(sent?.["edits"]).toEqual({
      objective: "Route invoices",
      non_functional: { latency_p95_target_ms: null, volume_per_day: 200 },
      business_rules: [
        { rule_id: "R1", statement: "Over 3000 goes to a person", deterministic: true },
        { rule_id: "R2", statement: "No tax number, no payment", deterministic: true },
      ],
    });
  });

  it("keeps what the person wrote on while the version was being saved", async () => {
    let current = specification();
    let finish = () => {};
    const stored = new Promise<void>((resolve) => (finish = resolve));
    const next = specification({
      version: 2,
      canonical_digest: digest("c"),
      business_rules: [{ rule_id: "R1", statement: "Over 3000 goes to a person", deterministic: true }],
    });
    renderSignedIn(<Improve scenarioId="REF-1" />, {
      ...handlers(() => current),
      store_specification: () =>
        stored.then(() => {
          current = next;
          return next;
        }),
    });
    await screen.findByLabelText(RULE);
    type(RULE, "Over 3000 goes to a person");
    click("Save as a new version");
    type(RULE, "Over 3000 goes to the owner");
    finish();

    expect(await screen.findByText(/has a newer version than the one you started from/)).toBeTruthy();
    expect(screen.getByDisplayValue("Over 3000 goes to the owner")).toBeTruthy();
  });

  it("takes in newer interview answers only after the person decided so, and keeps the input", async () => {
    let interview = 1;
    const reads = handlers(() => specification());
    const facts = (version: number) =>
      (version > 2 ? ["Rule one", "Rule two"] : ["Rule one"]).map((statement) => ({ fact_id: statement, statement }));
    const artifacts = () => ({
      artifacts: [
        { artifact_id: "sfx:REF-1:specification", kind: "specification", latest_version: 1 },
        { artifact_id: "sfx:REF-1:discovery", kind: "discovery", latest_version: interview },
      ],
      next_after_id: null,
    });
    const calls = renderSignedIn(
      <Improve scenarioId="REF-1" />,
      {
        ...reads,
        list_artifacts: artifacts,
        read_version: (body) =>
          body.artifact_id === "sfx:REF-1:discovery"
            ? { version: body.version, turns: [], inferred_facts: facts(body.version) }
            : reads.read_version?.(body),
        store_specification: () => specification({ version: 2 }),
      },
    );
    await screen.findByLabelText(RULE);
    expect(screen.queryByText(/The interview changed after this summary/)).toBeNull();
    type(RULE, "Over 3000 goes to a person");
    interview = 3;

    click("Save as a new version");
    expect(await screen.findByText(/Not saved: the interview changed since you started/)).toBeTruthy();
    expect(calls.some((call) => call.operation === "store_specification")).toBe(false);
    expect(screen.getByDisplayValue("Over 3000 goes to a person")).toBeTruthy();

    expect(await screen.findByText(/The interview changed after this summary/)).toBeTruthy();
    click("Keep my input and take in the newer answers");
    click("Save as a new version");

    expect(await screen.findByText("Saved as summary version 2.")).toBeTruthy();
    expect(calls.find((call) => call.operation === "store_specification")?.body["discovery_version"]).toBe(3);
  });

  it("does not ask about an interview that holds the same answers in a newer version", async () => {
    let interview = 1;
    const reads = handlers(() => specification());
    const calls = renderSignedIn(<Improve scenarioId="REF-1" />, {
      ...reads,
      list_artifacts: () => ({
        artifacts: [
          { artifact_id: "sfx:REF-1:specification", kind: "specification", latest_version: 1 },
          { artifact_id: "sfx:REF-1:discovery", kind: "discovery", latest_version: interview },
        ],
        next_after_id: null,
      }),
      read_version: (body) =>
        body.artifact_id === "sfx:REF-1:discovery"
          ? { version: body.version, turns: [], inferred_facts: [] }
          : reads.read_version?.(body),
      store_specification: () => specification({ version: 2 }),
    });
    await screen.findByLabelText(RULE);
    type(RULE, "Over 3000 goes to a person");
    interview = 2;
    click("Save as a new version");

    expect(await screen.findByText("Saved as summary version 2.")).toBeTruthy();
    expect(calls.find((call) => call.operation === "store_specification")?.body["discovery_version"]).toBe(2);
  });

  it("names the cases that failed before, next to the save, and previews without storing", async () => {
    const calls = renderSignedIn(<Improve scenarioId="REF-1" />, {
      ...handlers(() => specification()),
      preview_specification: () =>
        preview({
          previous_run: {
            run_id: "run-1",
            blueprint_version: 1,
            finished_at: "2026-01-02T03:05:05.000000Z",
            cases: [{ test_id: "T2", outcome: "FAIL" }],
          },
        }),
    });

    expect((await screen.findByText("T2")).closest("li")?.textContent).toMatch(/Case T2: fail/);
    expect(screen.getByText(/Nothing here says that they are fixed/)).toBeTruthy();

    type(RULE, "Over 3000 goes to a person");
    click("Preview before saving");

    expect(await screen.findByRole("region", { name: "Preview, nothing is stored" })).toBeTruthy();
    expect(calls.some((call) => call.operation === "store_specification")).toBe(false);
    const last = calls.filter((call) => call.operation === "preview_specification").at(-1);
    expect(last?.body["edits"]).toMatchObject({ business_rules: [{ statement: "Over 3000 goes to a person" }] });
  });

  it("compares two versions with both texts and the affected test cases", async () => {
    const at = (version: number) => ({
      schema_id: "s",
      artifact_id: "sfx:REF-1:specification",
      version,
      canonical_digest: digest(String(version)),
    });
    renderSignedIn(<Improve scenarioId="REF-1" />, {
      ...handlers(() => specification()),
      list_versions: () => ({
        versions: [1, 2].map((version) => ({
          artifact_ref: at(version),
          approval_binding_refs: [],
          created_at: "2026-01-02T03:04:05.000000Z",
          created_by: { actor_kind: "HUMAN", principal_id: "anna" },
        })),
        next_after_version: null,
      }),
      compare_versions: () => ({
        scenario_id: "REF-1",
        from_ref: at(1),
        to_ref: at(2),
        changes: [
          {
            section: "specification",
            key: "rule:R1",
            change: "CHANGED",
            before: '{"deterministic":true,"rule_id":"R1","statement":"Over 5000"}',
            after: '{"deterministic":true,"rule_id":"R1","statement":"Over 3000"}',
            binding_ids: [],
            test_ids: ["T9"],
          },
          { section: "specification", key: "title", change: "CHANGED", before: "PLAN", after: "CLIENT", binding_ids: [], test_ids: [] },
        ],
      }),
    });
    await screen.findByLabelText(RULE);

    click("Compare the summary versions");

    const row = (await screen.findByText("Over 3000")).closest("tr");
    expect(row?.textContent).toContain("Over 5000");
    expect(row?.textContent).toContain("T9");
    expect(row?.textContent).toContain("Rule R1");
    expect(row?.textContent).not.toMatch(/specification/i);
    // A title is shown as typed, also when it equals a code.
    expect(screen.getByText("PLAN")).toBeTruthy();
    expect(screen.getByText("CLIENT")).toBeTruthy();
  });

  it("shows a refused save", async () => {
    renderSignedIn(<Improve scenarioId="REF-1" />, {
      ...handlers(() => specification()),
      store_specification: notPermitted,
    });
    await screen.findByLabelText(RULE);
    type(RULE, "Changed");

    click("Save as a new version");

    expect(await screen.findByText("You may not do this here.")).toBeTruthy();
  });
});

describe("Improve and versions in Polish", () => {
  afterEach(() => vi.restoreAllMocks());

  const openPolish = (overrides: Handlers = {}) => {
    vi.spyOn(navigator, "languages", "get").mockReturnValue(["pl-PL"]);
    let current = specification();
    return renderSignedIn(
      <LanguageProvider>
        <Improve scenarioId="REF-1" />
      </LanguageProvider>,
      {
        ...handlers(() => current),
        store_specification: () => {
          current = specification({
            version: 2,
            canonical_digest: digest("b"),
            business_rules: [{ rule_id: "R1", statement: "Over 3000 goes to a person", deterministic: true }],
          });
          return current;
        },
        ...overrides,
      },
    );
  };

  it("changes a rule and sends the same edits as in English", async () => {
    const calls = openPolish();
    await screen.findByLabelText("Reguła R1");
    type("Reguła R1", "Over 3000 goes to a person");
    click("Zapisz jako nową wersję");

    expect(await screen.findByText("Zapisano jako podsumowanie w wersji 2.")).toBeTruthy();
    expect(screen.getByText("R1: „Over 5000 goes to a person” zmieniono na „Over 3000 goes to a person”")).toBeTruthy();
    expect(calls.find((call) => call.operation === "store_specification")?.body["edits"]).toEqual({
      objective: "Route invoices",
      business_rules: [{ rule_id: "R1", statement: "Over 3000 goes to a person", deterministic: true }],
    });
  });

  it("says in Polish that a save is refused", async () => {
    openPolish({ store_specification: notPermitted });
    await screen.findByLabelText("Reguła R1");
    type("Reguła R1", "Over 3000 goes to a person");
    click("Zapisz jako nową wersję");

    const alerts = await screen.findAllByRole("alert");
    expect(alerts[0]?.textContent).toContain("You may not do this here.");
    expect(alerts[0]?.textContent).toContain("To konto nie ma takich uprawnień.");
    expect(screen.queryByText(/Zapisano jako/)).toBeNull();
  });
});
