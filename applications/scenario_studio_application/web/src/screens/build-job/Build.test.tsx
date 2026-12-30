import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Schemas } from "../shared/api";
import { artifact, artifacts, button, click, digest, installDom, notPermitted, renderSignedIn } from "../testHarness";
import { Build } from "./Build";

installDom();

const job = {
  artifact_id: "sfx:REF-1:engineering-job:job-1",
  attempt: 1,
  max_attempts: 3,
  mode: "DETERMINISTIC_SCAFFOLD",
  job_state: "FAILED",
  failure: { code: "sfx.engineering.build_failed", message: "The build failed." },
  output: null,
  sef_job_ref: null,
  handoff_request_ref: { schema_id: "h", artifact_id: "sfx:REF-1:handoff", version: 1, canonical_digest: digest("4") },
} as Schemas["EngineeringJobRecord"];

const listed = artifacts(artifact("engineering-job", 1, "job-1"));

describe("Build", () => {
  it("says there is no job yet", async () => {
    renderSignedIn(<Build scenarioId="REF-1" />, { list_artifacts: artifacts() });

    expect(await screen.findByRole("heading", { name: "No build job yet" })).toBeTruthy();
  });

  it("shows the recorded job, its failure and the sandbox label", async () => {
    const calls = renderSignedIn(<Build scenarioId="REF-1" />, { list_artifacts: listed, show_job: () => job });

    expect(await screen.findByText("Failure: The build failed.")).toBeTruthy();
    expect(screen.getByText("! Sandbox only")).toBeTruthy();
    expect(button("Run security checks").getAttribute("aria-disabled")).toBe("true");
    expect(calls.find((call) => call.operation === "show_job")?.body["job_id"]).toBe("job-1");
  });

  it("says in plain words why the folder for generated code was refused", async () => {
    const failure = { code: "sfx.engineering.workspace_refused", message: "WorkspaceRefused: the handoff was refused" };
    renderSignedIn(<Build scenarioId="REF-1" />, { list_artifacts: listed, show_job: () => ({ ...job, failure }) });

    expect(await screen.findByText(/^Failure: The folder for generated code was refused/)).toBeTruthy();
    expect(screen.getByText(failure.message)).toBeTruthy();
    expect(screen.getByText(failure.code)).toBeTruthy();
  });

  it("shows a refused action next to it", async () => {
    renderSignedIn(<Build scenarioId="REF-1" />, {
      list_artifacts: listed,
      show_job: () => job,
      run_job: notPermitted,
    });
    await screen.findByText("Failure: The build failed.");

    click("Run this job");

    expect(await screen.findByText("You may not do this here.")).toBeTruthy();
  });
});
