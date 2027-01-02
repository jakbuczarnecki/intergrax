import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it, afterEach, beforeEach, vi } from "vitest";
import { LanguageProvider } from "../../language/context";
import type { Schemas } from "../shared/api";
import { artifact, artifacts, button, click, digest, installDom, notPermitted, refuse, renderSignedIn } from "../testHarness";
import { approvedDesign, caller } from "../buildPath.fixtures";
import { Build } from "./Build";

installDom();

const job = {
  artifact_id: "sfx:REF-1:engineering-job:job-1",
  created_at: "2026-01-02T03:04:05Z",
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

  it("keeps the answer of a run while the jobs are read again, then offers no second run", async () => {
    let state = "QUEUED";
    renderSignedIn(<Build scenarioId="REF-1" />, {
      list_artifacts: listed,
      show_job: () => ({ ...job, failure: null, job_state: state }),
      run_job: () => {
        state = "SUCCEEDED";
        return { ...job, failure: null, job_state: state };
      },
    });
    await screen.findByText(/^Recorded/);
    expect(button("Run this job").getAttribute("aria-disabled")).not.toBe("true");

    click("Run this job");

    expect(await screen.findByText("The job is now: Finished.")).toBeTruthy();
    expect(await screen.findByText("This job is finished.")).toBeTruthy();
    expect(screen.getByText("The job is now: Finished.")).toBeTruthy();
    expect(button("Run this job").getAttribute("aria-disabled")).toBe("true");
  });

  it("does not offer to run a failed job again and says what to do", async () => {
    renderSignedIn(<Build scenarioId="REF-1" />, { list_artifacts: listed, show_job: () => job });

    expect(await screen.findByText(/^This job has ended\. To build again, submit the approved design/)).toBeTruthy();
    expect(button("Run this job").getAttribute("aria-disabled")).toBe("true");
  });

  it("shows a refused action next to it", async () => {
    renderSignedIn(<Build scenarioId="REF-1" />, {
      list_artifacts: listed,
      show_job: () => ({ ...job, job_state: "QUEUED", failure: null }),
      run_job: notPermitted,
    });
    await screen.findByText("Recorded 2026-01-02 03:04 UTC. Attempt 1 of 3.");

    click("Run this job");

    expect(await screen.findByText("You may not do this here.")).toBeTruthy();
  });
});

describe("Submitting an approved design", () => {
  it("shows what is sent and submits it in the name of the person, the same on a retry", async () => {
    const calls = renderSignedIn(
      <Build scenarioId="REF-1" />,
      approvedDesign(false, {
        canonicalize: () => ({}),
        submit_engineering: () => refuse("sfx.port.unavailable", "Not reachable.", 503),
      }),
    );
    expect(await screen.findByText(/approved by maria/)).toBeTruthy();
    const sent = () => calls.filter((call) => call.operation === "submit_engineering").map((call) => call.body);
    for (const count of [1, 2]) {
      click("Submit for building");
      await waitFor(() => expect(sent()).toHaveLength(count));
      await screen.findByText("Not reachable.");
    }

    expect(sent()[1]).toEqual(sent()[0]);
    expect(sent()[0]?.["request"]).toMatchObject({
      approval_ref: "bind-1",
      mode: "DETERMINISTIC_SCAFFOLD",
      created_by: caller,
      blueprint_digest: digest("6"),
      canonical_digest: digest("9"),
      sef_intent_draft: null,
    });
    expect(button(/^Prepare an engineering draft/).getAttribute("aria-disabled")).toBe("true");
  });

  it("shows the prepared draft before it can be sent", async () => {
    const calls = renderSignedIn(
      <Build scenarioId="REF-1" />,
      approvedDesign(true, {
        canonicalize: () => ({}),
        prepare_engineering_draft: () => ({ text_untrusted: "Build the invoice matcher." }),
        submit_agentic_handoff: () => ({}),
      }),
    );
    await screen.findByText(/approved by maria/);

    click(/^Prepare an engineering draft/);
    expect(await screen.findByText("Build the invoice matcher.")).toBeTruthy();
    expect(calls.some((call) => call.operation === "submit_agentic_handoff")).toBe(false);
    click(/^Submit this draft/);

    await waitFor(() => expect(calls.some((call) => call.operation === "submit_agentic_handoff")).toBe(true));
    const body = calls.find((call) => call.operation === "submit_agentic_handoff")?.body;
    expect(body?.["request"]).toMatchObject({ mode: "AGENTIC_ENGINEERING", created_by: caller });
  });
});

describe("Build in Polish", () => {
  beforeEach(() => {
    vi.spyOn(navigator, "languages", "get").mockReturnValue(["pl-PL"]);
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  const polish = (handlers: Parameters<typeof renderSignedIn>[1]) =>
    renderSignedIn(
      <LanguageProvider>
        <Build scenarioId="REF-1" />
      </LanguageProvider>,
      handlers,
    );

  it("shows the recorded job, runs it and says its state", async () => {
    let state = "QUEUED";
    polish({
      list_artifacts: listed,
      show_job: () => ({ ...job, failure: null, job_state: state }),
      run_job: () => {
        state = "SUCCEEDED";
        return { ...job, failure: null, job_state: state };
      },
    });
    await screen.findByText("Zapisano 2 sty 2026, 03:04 UTC. Próba 1 z 3.");

    click("Uruchom to zadanie");

    expect(await screen.findByText("To zadanie jest zakończone.")).toBeTruthy();
  });

  it("shows a refused action next to it", async () => {
    polish({
      list_artifacts: listed,
      show_job: () => ({ ...job, job_state: "QUEUED", failure: null }),
      run_job: notPermitted,
    });
    await screen.findByText("Zapisano 2 sty 2026, 03:04 UTC. Próba 1 z 3.");

    click("Uruchom to zadanie");

    expect(await screen.findByText("You may not do this here.")).toBeTruthy();
  });
});
