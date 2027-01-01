import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { Dialog } from "./Dialog";

describe("the dialog", () => {
  beforeEach(() => {
    // jsdom has no modal dialog; like a browser, this one focuses the first control.
    HTMLDialogElement.prototype.showModal = function showModal() {
      this.open = true;
      this.querySelector<HTMLElement>("button, input, textarea")?.focus();
    };
    HTMLDialogElement.prototype.close = function close() {
      this.open = false;
    };
  });
  afterEach(cleanup);

  it("opens on its title when its first control is a button, so a second Enter decides nothing", () => {
    render(
      <Dialog open title="Approve the export?" onClose={() => undefined}>
        <button type="button">Approve</button>
      </Dialog>,
    );
    expect(document.activeElement).toBe(screen.getByRole("heading", { name: "Approve the export?" }));
  });

  it("opens on its first field", () => {
    render(
      <Dialog open title="Stop the run?" onClose={() => undefined}>
        <input aria-label="Reason" />
        <button type="button">Stop</button>
      </Dialog>,
    );
    expect(document.activeElement).toBe(screen.getByLabelText("Reason"));
  });
});
