import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { StaleInput } from "./StaleInput";

afterEach(cleanup);

function show(stale: boolean) {
  const [onKeep, onDiscard] = [vi.fn(), vi.fn()];
  render(
    <StaleInput
      stale={stale}
      onKeep={onKeep}
      discard="Discard my input and show the current version"
      onDiscard={onDiscard}
      carried={[{ at: "speed", name: "Speed", kind: "GONE", text: "2" }]}
    >
      There is a newer version.
    </StaleInput>,
  );
  return { onKeep, onDiscard };
}

describe("input that belongs to an older version", () => {
  it("is announced, and only the person's choice keeps or drops it", () => {
    const { onKeep, onDiscard } = show(true);

    expect(screen.getByRole("alert").textContent).toBe("There is a newer version.");
    expect(onKeep.mock.calls.length + onDiscard.mock.calls.length).toBe(0);
    fireEvent.click(screen.getByRole("button", { name: "Keep my input and use the newer version" }));
    expect([onKeep.mock.calls.length, onDiscard.mock.calls.length]).toEqual([1, 0]);
    fireEvent.click(screen.getByRole("button", { name: "Discard my input and show the current version" }));
    expect([onKeep.mock.calls.length, onDiscard.mock.calls.length]).toEqual([1, 1]);
  });

  it("offers no choice once it stands on the current version, and says what became of it", () => {
    show(false);

    expect(screen.queryByRole("button")).toBeNull();
    expect(screen.getByText(/Speed/)).toBeTruthy();
  });
});
