import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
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
