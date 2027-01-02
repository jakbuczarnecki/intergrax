import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { LanguageProvider } from "../../language/context";
import { click, installDom } from "../testHarness";
import { ConfirmAction } from "./ConfirmAction";

installDom();

function show(disabledReason?: string) {
  const onConfirm = vi.fn();
  render(
    <LanguageProvider>
      <ConfirmAction
        label="Stop"
        authority="L2"
        title="Stop it?"
        confirm="Yes, stop it"
        disabledReason={disabledReason}
        onConfirm={onConfirm}
      >
        <p>Nothing starts after this.</p>
      </ConfirmAction>
    </LanguageProvider>,
  );
  return onConfirm;
}

describe("ConfirmAction", () => {
  it("sends only after the dialog, which says what happens", () => {
    const onConfirm = show();
    expect(screen.queryByText("Nothing starts after this.")).toBeNull();
    click("Stop");
    expect(screen.getByText("Nothing starts after this.")).toBeDefined();
    expect(onConfirm).not.toHaveBeenCalled();
    click("Yes, stop it");
    expect(onConfirm).toHaveBeenCalledTimes(1);
    expect(screen.queryByText("Nothing starts after this.")).toBeNull();
  });

  it("does not open when there is a reason not to, and says the reason", () => {
    const onConfirm = show("Already stopped.");
    click("Stop");
    expect(screen.getByText("Already stopped.")).toBeDefined();
    expect(screen.queryByText("Nothing starts after this.")).toBeNull();
    expect(onConfirm).not.toHaveBeenCalled();
  });
});
