import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { LanguageProvider } from "../../language/context";
import { click, installDom, type } from "../testHarness";
import { DraftProvider } from "./drafts";
import type { Action } from "./hooks";
import { VersionApproval } from "./VersionApproval";

installDom();

const digest = `sha256:${"a".repeat(64)}`;

function show(approve = vi.fn(async () => "done")) {
  const action: Action = {
    busy: false,
    error: undefined,
    message: undefined,
    blocked: undefined,
    run: (work) => void work(),
  };
  render(
    <LanguageProvider>
      <DraftProvider>
        <VersionApproval version={3} digest={digest} draftKey="k" action={action} approve={approve} />
      </DraftProvider>
    </LanguageProvider>,
  );
  return approve;
}

describe("VersionApproval", () => {
  it("shows the exact version and digest and asks again before sending the reason", () => {
    const approve = show();
    expect(screen.getByText(/binds version 3 and no other/)).toBeTruthy();
    type("Reason", "  read it  ");
    click(/Approve version 3/);

    const dialog = screen.getByRole("dialog");
    expect(dialog.textContent).toContain("Approve version 3?");
    expect(dialog.textContent).toContain(digest);
    expect(approve).not.toHaveBeenCalled();

    click("Yes, approve it");
    expect(approve).toHaveBeenCalledWith("read it");
  });

  it("does not send without a reason", () => {
    const approve = show();
    type("Reason", "   ");
    click(/Approve version 3/);

    expect(screen.queryByRole("dialog")).toBeNull();
    expect(approve).not.toHaveBeenCalled();
  });
});
