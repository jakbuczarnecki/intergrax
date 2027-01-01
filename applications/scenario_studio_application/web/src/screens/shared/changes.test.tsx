import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { ChangedPart, Side } from "./changes";

afterEach(cleanup);

const part = (section: string, key: string) => {
  const { container } = render(<ChangedPart change={{ section, key }} />);
  return container.textContent;
};

describe("a change between two versions", () => {
  it.each([
    ["specification", "rule:BR-001", "Rule BR-001"],
    ["goal", "rule:BR-001", "Rule BR-001"],
    ["specification", "non_functional", "Volume and speed"],
    ["agent", "matcher", "Agent matcher"],
    ["binding", "bind:BR-001", "Platform part used bind:BR-001"],
    ["tool", "erp.read", "Tool erp.read"],
    ["blueprint", "workspace_path", "Folder of the generated code"],
    ["goal", "constructor", "constructor"],
  ])("names the part %s %s in words", (section, key, expected) => {
    expect(part(section, key)).toBe(expected);
  });

  it("shows the stored value in words and keeps the stored text as a technical detail", () => {
    const stored = '{"side_effect":"WRITE","tool_id":"erp.write"}';
    render(<Side text={stored} />);
    expect(screen.getByText(/it can change data/)).toBeTruthy();
    expect(screen.getByText(stored).closest("details")).toBeTruthy();
  });

  it("tells a side that is not there from plain text", () => {
    const { container, rerender } = render(<Side text={null} />);
    expect(container.textContent).toBe("not there");
    rerender(<Side text="Over 5000" />);
    expect(container.textContent).toBe("Over 5000");
  });
});
