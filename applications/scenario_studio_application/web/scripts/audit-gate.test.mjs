// @vitest-environment node
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { evaluateAudit, unlistedDependencies } from "./audit-gate.mjs";

const fixture = (name) => readFileSync(new URL(`./fixtures/${name}`, import.meta.url), "utf8");

describe("dependency gate", () => {
  it("passes a clean report", () => {
    expect(evaluateAudit(fixture("audit-clean.json")).ok).toBe(true);
  });

  it("detects a seeded high finding", () => {
    expect(evaluateAudit(fixture("audit-high.json"))).toEqual({ ok: false, reason: "1 high findings" });
  });

  it.each([
    fixture("audit-unreadable.txt"),
    "",
    "{}",
    '{"error":{"code":"ENOTFOUND"}}',
    '{"auditReportVersion":2,"metadata":{"vulnerabilities":{}}}',
  ])("fails closed on unreadable output %#", (output) => {
    expect(evaluateAudit(output).ok).toBe(false);
  });

  it("names a dependency that the allowlist does not have", () => {
    expect(unlistedDependencies({ dependencies: { a: "1" }, devDependencies: { b: "1" } }, { a: {} })).toEqual(["b"]);
  });
});
