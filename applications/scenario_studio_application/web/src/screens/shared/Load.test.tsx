// What was read stays on the screen while a failure lasts that says nothing about the content.
import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { SignInAgain } from "../../auth/SignInAgain";
import { click, installDom, NEVER, refuse, renderSignedIn, type } from "../testHarness";
import { Button } from "../../components/Button";
import { TextField } from "../../components/TextField";
import { useLatest, useLoad, useScope } from "./hooks";
import { Load } from "./parts";
import { useCallback, useState } from "react";

installDom();

function Note() {
  const [text, setText] = useState("");
  return <TextField label="Note" value={text} onChange={setText} />;
}

function Notes() {
  const { client } = useScope("REF-1");
  const state = useLoad("notes", () => client.call("list_scenarios", { workspace_id: "ws-1" } as never));
  return (
    <>
      <Button onClick={state.reload}>Read</Button>
      <Load state={state} label="the notes">
        {() => <Note />}
      </Load>
    </>
  );
}

type Answer = () => unknown;

function shown() {
  const host: { answer: Answer } = { answer: () => ({}) };
  renderSignedIn(
    <>
      <SignInAgain />
      <Notes />
    </>,
    { list_scenarios: () => host.answer() },
  );
  return host;
}

describe("a second read that fails", () => {
  it("keeps what is typed while the service is down, and says it is not current until a read succeeds", async () => {
    const host = shown();
    const note = await screen.findByLabelText<HTMLInputElement>("Note");
    type("Note", "half a sentence");

    host.answer = () => refuse("sfx.test.down", "The service is down.", 503);
    click("Read");
    await screen.findByText(/the notes was read earlier and is not current. Reading it again failed/);
    expect(screen.getByLabelText("Note")).toBe(note);

    host.answer = () => NEVER;
    click("Try again");
    await screen.findByText(/is not current. It is being read again/);
    expect(note.value).toBe("half a sentence");
  });

  it("drops the notice after a read that succeeds", async () => {
    const host = shown();
    await screen.findByLabelText("Note");
    host.answer = () => refuse("sfx.test.down", "The service is down.", 503);
    click("Read");
    await screen.findByText(/is not current/);
    host.answer = () => ({});
    click("Try again");
    await waitFor(() => expect(screen.queryByText(/is not current/)).toBeNull());
  });

  it("takes the content away when the person may not see it", async () => {
    const host = shown();
    await screen.findByLabelText("Note");
    host.answer = () => refuse("sfx.test.forbidden", "You may not see this.", 403);
    click("Read");
    await screen.findByText(/You may not see this/);
    expect(screen.queryByLabelText("Note")).toBeNull();
  });
});

function Latest() {
  const { client } = useScope("REF-1");
  const load = useCallback(() => client.call("list_scenarios", { workspace_id: "ws-1" } as never), [client]);
  const state = useLatest(load);
  return (
    <>
      <Button onClick={state.reload}>Read</Button>
      <Load retry={false} state={state} label="the notes">
        {() => <Note />}
      </Load>
    </>
  );
}

describe("a second read of what stays while it is read again", () => {
  it("keeps the content while the service is down and drops it for good after a refusal", async () => {
    const host: { answer: Answer } = { answer: () => ({}) };
    renderSignedIn(<Latest />, { list_scenarios: () => host.answer() });
    await screen.findByLabelText("Note");

    host.answer = () => refuse("sfx.test.down", "The service is down.", 503);
    click("Read");
    await screen.findByText(/is not current. Reading it again failed/);
    expect(screen.getByLabelText("Note")).toBeTruthy();

    host.answer = () => refuse("sfx.test.forbidden", "You may not read this.", 403);
    click("Try again");
    await waitFor(() => expect(screen.queryByLabelText("Note")).toBeNull());

    host.answer = () => refuse("sfx.test.down", "The service is down again.", 503);
    click("Read");
    await screen.findByText(/The service is down again/);
    expect(screen.queryByLabelText("Note")).toBeNull();
  });
});
