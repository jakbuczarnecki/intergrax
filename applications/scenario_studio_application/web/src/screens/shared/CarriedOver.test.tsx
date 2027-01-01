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
const tell = (_part: string, value: unknown) => (Array.isArray(value) ? value.join(", ") : String(value));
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

  it("does not take another order of the fields for a change", () => {
    const shape: Names = { needs: { N1: "Need one" } };
    const was = { needs: { N1: { part: "a", tools: [{ id: "t", use: "u" }] } } };
    const mine = { needs: { N1: { tools: [{ use: "u", id: "t" }], part: "a" } } };
    const now = { needs: { N1: { part: "b", tools: [{ id: "t", use: "u" }] } } };
    expect(carryOver({ input: was, names: shape }, mine, { input: now, names: shape })).toEqual({
      value: now,
      carried: [],
    });
  });

  it("names what both changed, what is worded otherwise and what is not there any more", () => {
    const mine = { rules: { R1: "mine", R2: "mine too", R3: "lost" }, tools: ["x", "z"], speed: "1" };
    const now = { rules: { R1: "newer", R2: "b" }, tools: ["y"], speed: "1" };
    const later = { rules: { R1: "Rule one", R2: "Another rule" }, tools: "Tools", speed: "Speed" };

    const { value, carried } = carryOver({ input: before, names }, mine, { input: now, names: later }, { tell });
    expect(value).toEqual({ rules: { R1: "mine", R2: "mine too" }, tools: ["x", "z"], speed: "1" });
    expect(carried).toEqual([
      { at: "rules/R1", name: "Rule one", kind: "BOTH", text: "newer" },
      { at: "rules/R2", name: "Another rule", kind: "RENAMED", text: "Rule two" },
      { at: "rules/R3", name: "Rule three", kind: "GONE", text: "lost" },
      { at: "tools", name: "Tools", kind: "BOTH", text: "y" },
    ]);

    render(<CarriedOver carried={carried} />);
    expect(screen.getAllByRole("listitem").map((item) => item.textContent)).toEqual([
      "Rule one (the newer version says: newer)",
      "Tools (the newer version says: y)",
      "Another rule (it was: Rule two)",
      "Rule three (you had: lost)",
    ]);
  });

  it("keeps telling what an earlier change of version told, as long as the input stands", () => {
    const own = (rules: Record<string, string>) => ({ rules, tools: ["x"], speed: "1" });
    const at = (rules: Record<string, string>, words: Record<string, string>) => ({
      input: own(rules),
      names: { ...names, rules: words },
    });
    const second = at({ R1: "newer", R2: "b" }, { R1: "Rule one", R2: "Another rule" });
    const first = carryOver({ input: before, names }, own({ R1: "mine", R2: "mine too", R3: "lost" }), second);
    expect(first.carried.map((item) => item.kind)).toEqual(["BOTH", "RENAMED", "GONE"]);

    const third = at({ R1: "newest", R2: "b" }, { R1: "Rule one", R2: "Yet another rule" });
    const next = carryOver(second, first.value, third, { earlier: first.carried });
    expect(next.value.rules).toEqual({ R1: "mine", R2: "mine too" });
    expect(next.carried).toEqual([
      { at: "rules/R3", name: "Rule three", kind: "GONE", text: "lost" },
      { at: "rules/R1", name: "Rule one", kind: "BOTH", text: "newest" },
      { at: "rules/R2", name: "Yet another rule", kind: "RENAMED", text: "Rule two" },
    ]);

    // Nothing but the version moved: the person still replaces what somebody else wrote.
    const again = carryOver(third, next.value, third, { earlier: next.carried });
    expect(again.carried).toEqual(next.carried);

    // The person took the other text over, so there is nothing to tell about it any more.
    const given = carryOver(third, own({ R1: "newest", R2: "b" }), third, { earlier: next.carried });
    expect(given.carried.map((item) => item.at)).toEqual(["rules/R3"]);
  });

  it("reports nothing where both wrote the same", () => {
    const mine = { ...before, speed: "2" };
    expect(carryOver({ input: before, names }, mine, { input: mine, names })).toEqual({ value: mine, carried: [] });
  });
});
