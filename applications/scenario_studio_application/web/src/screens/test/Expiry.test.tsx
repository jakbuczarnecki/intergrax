// A token that expires while a person fills in the Test screen takes nothing of it away (UX 6.10).
import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { SignInAgain } from "../../auth/SignInAgain";
import { artifacts, click, installDom, refuse, renderSignedIn, type, type Handlers } from "../testHarness";
import { approvedDesign } from "../buildPath.fixtures";
import { Test } from "./Test";

installDom();

const held = (kind: string, id = `sfx:REF-1:${kind}`) => ({ artifact_id: id, kind, latest_version: 1 });

/** Every read and write is refused from the run on, until the person has given a new token. */
function expiring(session: { expired: boolean }): Handlers {
  const base: Record<string, unknown> = {
    ...approvedDesign(true),
    list_artifacts: artifacts(
      held("lifecycle"),
      held("blueprint"),
      held("specification"),
      held("test-plan"),
      held("engineering-job", "sfx:REF-1:engineering-job:job-1"),
    ),
    run_sandbox: () => {
      session.expired = true;
    },
  };
  const guarded = Object.entries(base).map(([operation, handler]) => [
    operation,
    (body: unknown) => {
      const record = (handler as (value: unknown) => unknown)(body);
      return session.expired ? refuse("auth.token_expired", "The token expired.", 401) : record;
    },
  ]);
  return Object.fromEntries(guarded) as Handlers;
}

const file = () => screen.getByLabelText<HTMLInputElement>("File of the acceptance cases");
const mode = () => screen.getByLabelText<HTMLSelectElement>("How the work is led");

describe("the Test screen when the token expires", () => {
  it("keeps the chosen file and the chosen value over a refused run and re-read", async () => {
    const session = { expired: false };
    const calls = renderSignedIn(
      <>
        <SignInAgain />
        <Test scenarioId="REF-1" />
      </>,
      expiring(session),
    );
    await screen.findByLabelText("How the work is led");
    const chosen = new File(['{"specification_ref":{},"criteria":[]}'], "cases.json", { type: "application/json" });
    const input = file();
    fireEvent.change(input, { target: { files: [chosen] } });
    const select = mode();
    fireEvent.change(select, { target: { value: "ASSISTED" } });
    const readsBefore = calls.filter((call) => call.operation === "list_artifacts").length;

    click(/Run sandbox tests/);

    await screen.findByRole("heading", { name: "Sign in again" });
    await screen.findByText(/What you see of the test plan .* is not current/);
    expect(calls.filter((call) => call.operation === "list_artifacts").length).toBeGreaterThan(readsBefore);
    expect(file()).toBe(input);
    expect(mode()).toBe(select);

    session.expired = false;
    type("Access token", "second-token");
    click("Continue");

    await waitFor(() => expect(screen.queryByText(/is not current/)).toBeNull());
    expect(file()).toBe(input);
    expect(input.files?.[0]?.name).toBe("cases.json");
    expect(mode()).toBe(select);
    expect(select.value).toBe("ASSISTED");
  });
});
