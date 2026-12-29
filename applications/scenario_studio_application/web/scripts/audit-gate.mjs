// Dependency gate (SFX-P9-03, OD-SFX-14): `npm audit` findings and the direct dependency allowlist.
// Everything that cannot be read fails the gate.
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

const BLOCKING = ["high", "critical"];

/** @returns {{ ok: boolean, reason: string }} */
export function evaluateAudit(text) {
  let report;
  try {
    report = JSON.parse(text);
  } catch {
    return { ok: false, reason: "audit output is not JSON" };
  }
  const counts = report?.metadata?.vulnerabilities;
  if (report?.error || report?.auditReportVersion !== 2 || typeof counts !== "object" || counts === null) {
    return { ok: false, reason: "audit output is not a complete npm audit report" };
  }
  if (!BLOCKING.every((severity) => Number.isInteger(counts[severity]) && counts[severity] >= 0)) {
    return { ok: false, reason: "audit output has no severity counts" };
  }
  const found = BLOCKING.filter((severity) => counts[severity] > 0);
  if (found.length > 0) {
    return { ok: false, reason: found.map((severity) => `${counts[severity]} ${severity}`).join(", ") + " findings" };
  }
  return { ok: true, reason: "no high or critical finding" };
}

/** @returns {string[]} direct dependencies that the allowlist does not name */
export function unlistedDependencies(manifest, allowlist) {
  const direct = { ...manifest.dependencies, ...manifest.devDependencies };
  return Object.keys(direct).filter((name) => !Object.hasOwn(allowlist, name));
}

function readJson(relative) {
  return JSON.parse(readFileSync(new URL(relative, import.meta.url), "utf8"));
}

function auditOutput() {
  const inputIndex = process.argv.indexOf("--input");
  if (inputIndex !== -1) {
    return readFileSync(resolve(process.argv[inputIndex + 1] ?? ""), "utf8");
  }
  // Set by npm for its scripts; running npm through node needs no shell on any platform.
  const npm = process.env.npm_execpath;
  if (!npm) {
    return "";
  }
  return spawnSync(process.execPath, [npm, "audit", "--json"], { encoding: "utf8", timeout: 120_000 }).stdout ?? "";
}

function main() {
  const unlisted = unlistedDependencies(readJson("../package.json"), readJson("../dependency-allowlist.json"));
  const verdict = evaluateAudit(auditOutput());
  if (unlisted.length > 0) {
    console.error(`dependency gate: not in dependency-allowlist.json: ${unlisted.join(", ")}`);
  }
  console.log(`dependency gate: ${verdict.ok ? "PASS" : "FAIL"}: ${verdict.reason}`);
  process.exit(verdict.ok && unlisted.length === 0 ? 0 : 1);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
