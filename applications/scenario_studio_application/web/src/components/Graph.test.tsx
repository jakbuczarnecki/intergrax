import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { Graph } from "./Graph";

afterEach(cleanup);

describe("Graph", () => {
  it("draws the boxes and arrows it is given, dashed where asked, and is named for a screen reader", () => {
    const { container } = render(
      <Graph
        label="Scenarios and links"
        nodes={[
          { id: "a", title: "a", note: "In use" },
          { id: "b", title: "b", note: "Not yet", dashed: true },
        ]}
        edges={[
          { from: "a", to: "b", label: "report", dashed: true },
          { from: "a", to: "missing", label: "not drawn" },
        ]}
      />,
    );
    expect(screen.getByRole("img", { name: "Scenarios and links" })).toBeTruthy();
    expect(screen.getByText("report")).toBeTruthy();
    expect(screen.queryByText("not drawn")).toBeNull();
    expect(container.querySelectorAll("rect")).toHaveLength(2);
    expect(container.querySelectorAll(".graph-dashed")).toHaveLength(2);
  });
});
