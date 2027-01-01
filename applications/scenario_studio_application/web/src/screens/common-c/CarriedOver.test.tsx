import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { CarriedOver, carryOver, type Names } from "./CarriedOver";

afterEach(cleanup);

interface Input {
  rules: Record<string, string>;
  tools: string[];
  speed: string;
}

const names: Names = { rules: { R1: "Rule one", R2: "Rule two", R3: "Rule three" }, tools: "Tools", speed: "Speed" };
const before: Input = { rules: { R1: "a", R2: "b", R3: "c" }, tools: ["x"], speed: "1" };

describe("input carried over to a newer version", () => {
  it("keeps what the person changed and takes the rest from the newer version", () => {
    const mine = { rules: { R1: "mine", R2: "b", R3: "c" }, tools: ["x"], speed: "2" };
    const now = { rules: { R1: "a", R2: "newer", R3: "c", R4: "added" }, tools: ["x", "y"], speed: "1" };

    expect(carryOver({ input: before, names }, mine, { input: now, names })).toEqual({
      value: { rules: { R1: "mine", R2: "newer", R3: "c", R4: "added" }, tools: ["x", "y"], speed: "2" },
      carried: [],
    });
  });

  it("names what both changed, what is worded otherwise and what is not there any more", () => {
    const mine = { rules: { R1: "mine", R2: "mine too", R3: "lost" }, tools: ["x", "z"], speed: "1" };
    const now = { rules: { R1: "newer", R2: "b" }, tools: ["y"], speed: "1" };
    const later = { rules: { R1: "Rule one", R2: "Another rule" }, tools: "Tools", speed: "Speed" };

    const { value, carried } = carryOver({ input: before, names }, mine, { input: now, names: later });
    expect(value).toEqual({ rules: { R1: "mine", R2: "mine too" }, tools: ["x", "z"], speed: "1" });
    expect(carried).toEqual([
      { name: "Rule one", kind: "BOTH", text: "newer" },
      { name: "Another rule", kind: "RENAMED", text: "Rule two" },
      { name: "Rule three", kind: "GONE", text: "lost" },
      { name: "Tools", kind: "BOTH", text: "" },
    ]);

    render(<CarriedOver carried={carried} />);
    expect(screen.getAllByRole("listitem").map((item) => item.textContent)).toEqual([
      "Rule one (the newer version says: newer)",
      "Tools",
      "Another rule (it was: Rule two)",
      "Rule three (you wrote: lost)",
    ]);
  });

  it("reports nothing where both wrote the same", () => {
    const mine = { ...before, speed: "2" };
    expect(carryOver({ input: before, names }, mine, { input: mine, names })).toEqual({ value: mine, carried: [] });
  });
});
