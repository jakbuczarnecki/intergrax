import { fireEvent, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LanguageProvider } from "../../language/context";
import type { Schemas } from "../shared/api";
import { click, digest, installDom, notPermitted, renderSignedIn, store, type Handlers } from "../testHarness";
import { Dossier } from "./Dossier";

installDom();

const dossier = (version: number, char: string) =>
  ({
    artifact_id: "sfx:REF-1:admission-dossier",
    canonical_digest: digest(char),
    schema_version: "sfx.scenario_admission_dossier.v1",
    tenant_id: "tenant-1",
    version,
    is_admission: false,
    package: { package_id: "ref1", package_version: "0.1.0", package_checksum: digest("7") },
    engineering_evidence_bundle_digest: digest("8"),
    qualification_record_refs: [
      { schema_id: "sfx.scenario_qualification_record.v1", artifact_id: "sfx:REF-1:qualification", version: 3, canonical_digest: digest("9") },
    ],
    admission_owner_ref: null,
    canonical_artifacts: [],
    security_gate_results: [],
    known_limitations: ["Synthetic data only"],
    required_integrations_for_prod_q: [],
  }) as unknown as Schemas["ScenarioAdmissionDossier"];

function handlers(current: () => Schemas["ScenarioAdmissionDossier"]): Handlers {
  const reads = store({ "sfx:REF-1:admission-dossier": null });
  return {
    ...reads,
    read_version: (body) =>
      body.artifact_id === "sfx:REF-1:admission-dossier" ? current() : reads.read_version?.(body),
  };
}


describe("Qualification and dossier", () => {
  it("says the scenario is not certified and has no dossier", async () => {
    renderSignedIn(<Dossier scenarioId="REF-1" />, store({}));

    expect(await screen.findByText("The scenario is not certified.")).toBeTruthy();
    expect(screen.getByText("No dossier is assembled.")).toBeTruthy();
  });

  it("lists what is missing when the server assembles nothing", async () => {
    renderSignedIn(<Dossier scenarioId="REF-1" />, {
      ...store({}),
      dossier_assemble: () => ({ dossier: null, missing: [{ part: "run", reason: "no run named" }] }),
    });
    await screen.findByText("No dossier is assembled.");

    click("Assemble");

    expect(await screen.findByText("no run named")).toBeTruthy();
  });

  it("names the package and the evidence that the export carries", async () => {
    renderSignedIn(<Dossier scenarioId="REF-1" />, handlers(() => dossier(1, "d")));

    const text = (await screen.findByRole("heading", { name: "What was built" })).parentElement?.textContent;
    expect(text).toContain("Package ref1 version 0.1.0");
    expect(screen.getByRole("button", { name: `Digest ${digest("7")}` })).toBeTruthy();
    expect(screen.getByRole("button", { name: `Digest ${digest("8")}` })).toBeTruthy();
    expect(text).toContain("Who decides on an admission: not recorded");
    expect(screen.getByRole("button", { name: /Open qualification record version 3/ })).toBeTruthy();
  });

  it("opens the report a security gate was read from", async () => {
    const gate = { gate_id: "PROMPT_INJECTION", status: "PASS", evidence_ref: "sfx:REF-1:safety-report:v1" };
    const reads = store({
      "sfx:REF-1:admission-dossier": null,
      "sfx:REF-1:safety-report": { version: 2, canonical_digest: digest("a"), summary: "One attack went through." },
    });
    const calls = renderSignedIn(<Dossier scenarioId="REF-1" />, {
      ...reads,
      read_version: (body) =>
        body.artifact_id === "sfx:REF-1:admission-dossier"
          ? { ...dossier(1, "d"), security_gate_results: [gate] }
          : body.artifact_id === "sfx:REF-1:safety-report" && body.version === 1
            ? { version: 1, canonical_digest: digest("b"), summary: "All attacks were refused." }
            : reads.read_version?.(body),
    });
    await screen.findByText("Synthetic data only");

    screen.getByRole("button", { name: /^Evidence 1 of 1 for/ }).click();

    expect((await screen.findAllByText(/All attacks were refused/)).length).toBeGreaterThan(0);
    // The gate was decided on version 1, not on the newer one.
    expect(screen.queryByText(/One attack went through/)).toBeNull();
    expect(calls.some((call) => call.operation === "read_evidence")).toBe(false);
    expect(calls.at(-1)?.body).toMatchObject({ artifact_id: "sfx:REF-1:safety-report", version: 1 });
  });

  it("approves and exports the reviewed version", async () => {
    const calls = renderSignedIn(<Dossier scenarioId="REF-1" />, {
      ...handlers(() => dossier(1, "d")),
      approve_dossier_export: () => ({ binding_id: "b-1" }),
      dossier_export: () => ({}),
    });
    await screen.findByText("Synthetic data only");

    click("Approve and export");
    expect(screen.getByRole("dialog").textContent).toContain(digest("d"));
    fireEvent.change(screen.getByLabelText("Reason"), { target: { value: "All checks are recorded." } });
    screen.getByRole("checkbox").click();
    click("Approve version 1");

    expect(await screen.findByText("Dossier version 1 approved for export and exported.")).toBeTruthy();
    const sent = calls.find((call) => call.operation === "dossier_export")?.body;
    expect(sent).not.toHaveProperty("canonical_digest");
    expect(sent).not.toHaveProperty("tenant_id");
    expect(calls.find((call) => call.operation === "approve_dossier_export")?.body).toMatchObject({
      reviewed_digest: digest("d"),
      reason: "All checks are recorded.",
    });
  });

  it("blocks the approval of a dossier that changed", async () => {
    let current = dossier(1, "d");
    const calls = renderSignedIn(
      <Dossier scenarioId="REF-1" />,
      handlers(() => current),
    );
    await screen.findByText("Synthetic data only");
    current = dossier(2, "e");

    click("Approve and export");
    fireEvent.change(screen.getByLabelText("Reason"), { target: { value: "All checks are recorded." } });
    screen.getByRole("checkbox").click();
    click("Approve version 1");

    expect(await screen.findByText(/Not approved: the current dossier is not the version you reviewed/)).toBeTruthy();
    expect(calls.some((call) => call.operation === "approve_dossier_export")).toBe(false);
  });

  it("shows that the requester may not approve", async () => {
    renderSignedIn(<Dossier scenarioId="REF-1" />, {
      ...handlers(() => dossier(1, "d")),
      approve_dossier_export: notPermitted,
    });
    await screen.findByText("Synthetic data only");

    click("Approve and export");
    fireEvent.change(screen.getByLabelText("Reason"), { target: { value: "All checks are recorded." } });
    screen.getByRole("checkbox").click();
    click("Approve version 1");

    expect(await screen.findByText("You may not do this here.")).toBeTruthy();
  });
});

describe("Qualification and dossier in Polish", () => {
  afterEach(() => vi.restoreAllMocks());

  const openPolish = (overrides: Handlers = {}) => {
    vi.spyOn(navigator, "languages", "get").mockReturnValue(["pl-PL"]);
    return renderSignedIn(
      <LanguageProvider>
        <Dossier scenarioId="REF-1" />
      </LanguageProvider>,
      { ...handlers(() => dossier(1, "d")), ...overrides },
    );
  };

  it("approves and exports the reviewed version with the same request as in English", async () => {
    const calls = openPolish({ approve_dossier_export: () => ({ binding_id: "b-1" }), dossier_export: () => ({}) });
    await screen.findByText("Synthetic data only");
    expect(screen.getByRole("heading", { level: 1, name: "Kwalifikacja i dossier" })).toBeTruthy();

    click("Zatwierdź i eksportuj");
    fireEvent.change(screen.getByLabelText("Powód"), { target: { value: "All checks are recorded." } });
    screen.getByRole("checkbox").click();
    click("Zatwierdź wersję 1");

    expect(await screen.findByText("Dossier w wersji 1 zatwierdzono do eksportu i wyeksportowano.")).toBeTruthy();
    expect(calls.find((call) => call.operation === "approve_dossier_export")?.body).toMatchObject({
      reviewed_digest: digest("d"),
      reason: "All checks are recorded.",
    });
  });

  it("says in Polish that the requester may not approve", async () => {
    openPolish({ approve_dossier_export: notPermitted });
    await screen.findByText("Synthetic data only");

    click("Zatwierdź i eksportuj");
    fireEvent.change(screen.getByLabelText("Powód"), { target: { value: "All checks are recorded." } });
    screen.getByRole("checkbox").click();
    click("Zatwierdź wersję 1");

    const alerts = await screen.findAllByRole("alert");
    expect(alerts[0]?.textContent).toContain("You may not do this here.");
    expect(alerts[0]?.textContent).toContain("To konto nie ma takich uprawnień.");
  });
});
