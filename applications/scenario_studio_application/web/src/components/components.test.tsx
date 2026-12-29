import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Button } from "./Button";
import { Digest } from "./Digest";
import { Field } from "./Field";

afterEach(cleanup);

describe("base components", () => {
  it("states why a button is disabled and does not act", () => {
    const click = vi.fn();
    render(
      <Button disabledReason="Request an approval first." onClick={click}>
        Build
      </Button>,
    );
    const button = screen.getByRole("button", { name: "Build" });

    fireEvent.click(button);

    expect(click).not.toHaveBeenCalled();
    expect(button.getAttribute("aria-disabled")).toBe("true");
    const reason = document.getElementById(button.getAttribute("aria-describedby") ?? "");
    expect(reason?.textContent).toBe("Request an approval first.");
  });

  it("never enables an L3 control", () => {
    render(<Button authority="L3">Deploy</Button>);
    expect(screen.getByRole("button").getAttribute("aria-disabled")).toBe("true");
  });

  it("shows the full digest on focus", () => {
    const value = `sha256:${"ab".repeat(32)}`;
    render(<Digest value={value} />);
    const digest = screen.getByRole("button");
    expect(digest.textContent).not.toBe(value);

    fireEvent.focus(digest);

    expect(digest.textContent).toBe(value);
  });

  it("ties a field error to its control", () => {
    render(
      <Field label="Name" error={{ message: "required", pointer: "/name" }}>
        {(control) => <input {...control} />}
      </Field>,
    );
    const input = screen.getByLabelText("Name");
    expect(input.getAttribute("aria-invalid")).toBe("true");
    const described = document.getElementById(input.getAttribute("aria-describedby") ?? "");
    expect(described?.textContent).toContain("/name");
  });
});
