import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import {
  button,
  click,
  digest,
  installDom,
  lifecycle,
  recordedRun,
  renderSignedIn,
  store,
  type,
  typeRunIds,
  type Handlers,
} from "../testHarness";
import { Dossier } from "./Dossier";
import { wordsIn } from "../shared/words";

const { words } = wordsIn("en");

installDom();

const qualification = {
  artifact_id: "sfx:REF-1:qualification:sandbox_tested",
  schema_version: "sfx.scenario_qualification_record.v1",
  canonical_digest: digest("7"),
  version: 1,
  qualification_level: "SANDBOX_TESTED",
  verdict: "PASS",
  implementer: { actor_kind: "HUMAN", principal_id: "anna" },
  verifier: null,
  checks: [{ check_id: "HO-1", status: "PASS", evidence_ref: null }],
  limitations: ["Checks nobody stated a result for: HO-2, TEST_PLAN.", "PASS only with APPROVED data, see blueprint"],
};

const host = (extra: Handlers, records: Record<string, unknown> = {}): Handlers => ({
  ...store({ "sfx:REF-1:lifecycle": { ...lifecycle, to: "SANDBOX_TESTED" }, ...records }),
  list_sandbox_runs: () => ({
    scenario_id: "REF-1",
    runs: [recordedRun({ run_id: "run-1", job_id: "job-1", evaluations: [] })],
    unfinished: [],
    next_after_id: null,
  }),
  ...extra,
});

describe("Qualification", () => {
  it("records only the checks and the verdict a person states, never a preselected one", async () => {
    const calls = renderSignedIn(<Dossier scenarioId="REF-1" />, host({ record_qualification: () => ({}) }));
    await screen.findByRole("heading", { name: "Record a qualification" });
    // Without a run there is nothing a statement could be about.
    expect(screen.queryByLabelText("Verdict")).toBeNull();
    typeRunIds();
    const verdict = (await screen.findByLabelText("Verdict")) as HTMLSelectElement;
    expect(verdict.value).toBe("");
    expect(Array.from(verdict.options, (option) => option.text)).toContain(words("PASS"));
    type("Test plan", "PASS");
    expect(button("Record the qualification").getAttribute("aria-disabled")).toBe("true");
    type("Verdict", "PASS");
    click("Record the qualification");

    expect(await screen.findByText("The qualification is recorded.")).toBeTruthy();
    expect(calls.find((call) => call.operation === "record_qualification")?.body).toMatchObject({
      job_id: "job-1",
      run_id: "run-1",
      verdict: "PASS",
      checks: [{ check_id: "TEST_PLAN", status: "PASS", evidence_ref: null }],
      limitations: [],
    });
  });

  it("certifies exactly the reviewed version after a confirmation", async () => {
    const calls = renderSignedIn(
      <Dossier scenarioId="REF-1" />,
      host({ certify_sandbox: () => ({}) }, { "sfx:REF-1:qualification:sandbox_tested": qualification }),
    );
    await screen.findByRole("button", { name: /^Certify in the sandbox/ });
    click("Certify in the sandbox");
    expect(screen.getByText(digest("7"))).toBeTruthy();
    expect(
      screen.getByText('Checks nobody stated a result for: "A person submitted the engineering request", "Test plan".'),
    ).toBeTruthy();
    // What a person typed is repeated as typed.
    expect(screen.getByText("PASS only with APPROVED data, see blueprint")).toBeTruthy();
    expect(button("Certify version 1").getAttribute("aria-disabled")).toBe("true");
    fireEvent.click(screen.getByRole("checkbox"));
    click("Certify version 1");

    await waitFor(() => expect(calls.some((call) => call.operation === "certify_sandbox")).toBe(true));
    expect(calls.find((call) => call.operation === "certify_sandbox")?.body).toMatchObject({
      reviewed_digest: digest("7"),
      qualification_ref: { artifact_id: qualification.artifact_id, version: 1, canonical_digest: digest("7") },
    });
  });
});
