import type { Schemas } from "./api";
import type { Principal, ScenarioSummary } from "./types";

// Business words for server codes. The code stays visible in a technical detail; no status is derived here.
const WORDS: Record<string, string> = {
  DRAFT: "Draft",
  DISCOVERED: "Problem understood",
  SPECIFIED: "Specification written",
  BLUEPRINTED: "Blueprint ready",
  APPROVED: "Approved",
  BUILDING: "Building",
  BUILT: "Built",
  SANDBOX_TESTED: "Tested in the sandbox",
  SANDBOX_CERTIFIED: "Certified for the sandbox",
  ADMISSION_DOSSIER_READY: "Admission dossier ready",
  DISCOVERING: "Understanding the problem",
  GOAL_LOCKED: "Goal fixed",
  ENVELOPE_APPROVED: "Limits approved",
  ITERATING: "Trying candidates",
  CHAMPION_FROZEN: "Champion fixed",
  CLOSED: "Closed",
  PLAN: "Planned",
  HANDOFF_PENDING: "Waiting for the build request",
  BUILD_BOUND: "Build recorded",
  EVAL_PENDING: "Waiting for evaluation",
  EVALUATED: "Evaluated",
  ARCHIVED: "Archived",
  QUEUED: "Waiting to start",
  RUNNING: "Running",
  WAITING: "Waiting for something else",
  SUCCEEDED: "Finished",
  FAILED: "Failed",
  FAIL: "Failed",
  DEAD_LETTERED: "Given up after repeated failures",
  PARTIAL: "Partly finished",
  ABORTED: "Stopped",
  PASS: "Passed",
  PASSED: "Passed",
  SKIPPED: "Skipped",
  ERROR: "Error",
  ERRORED: "The check itself failed",
  BLOCKED: "Blocked",
  COMPLETED: "Ran to the end",
  NOT_RUN: "Did not run",
  NOT_APPLICABLE: "Does not apply",
  INSUFFICIENT_EVIDENCE: "Not enough evidence to decide",
  BLOCKED_POLICY: "Blocked by policy",
  BLOCKED_ENVIRONMENT: "Blocked by the environment",
  POSITIVE: "Expected to work",
  NEGATIVE: "Expected to be refused or handled",
  SECURITY: "Security",
  PERFORMANCE: "Speed",
  EVAL: "Quality",
  DETERMINISTIC_SCAFFOLD: "Fixed scaffold",
  AGENTIC_ENGINEERING: "Agent engineering",
  TRANSITION: "State change",
  ARTIFACT_REVISION: "New version of a document",
  DESIGNED_ANSWER: "Answer to a question",
  DESIGNED_APPROVAL: "Approval",
  MANUAL_EDIT: "Manual edit",
  AUTOMATED: "Automatic",
  HUMAN: "Person",
  SYSTEM: "System",
  AGENT: "Agent",
  ADDED: "Added",
  CHANGED: "Changed",
  REMOVED: "Removed",
  ESTIMATE: "Estimate",
  MEASURED: "Measured",
  OPERATOR_PROVIDED: "Stated by a person",
  ESTIMATED: "Estimated",
  ANSWERED: "You said",
  INFERRED: "The system inferred this",
  DEFAULT: "Default value",
  DOCUMENT: "From a document",
  CURRENT: "Covers the current version",
  SUPERSEDED: "Covers an older version only",
  UNVERIFIED: "Not confirmed by the decision record",
  BLUEPRINT_APPROVAL: "Approval of the blueprint",
  SANDBOX_CERTIFICATION: "Sandbox certification",
  DOSSIER_EXPORT: "Approval to export the dossier",
  SANDBOX_ONLY: "Sandbox only",
  STUDIO: "Scenario Studio",
  CLI: "the command line",
  MCP: "an assistant (MCP)",
  IDE: "the code editor (IDE)",
  listed: "Listed",
  deprecated: "Deprecated",
  retired: "Retired",
  write_confinement: "Writes stay inside the workspace",
  no_self_escalation: "Cannot give itself more rights",
  agent_lifecycle: "Agent lifecycle rules",
  sast_ruff: "Code scan (Ruff)",
  sast_semgrep: "Code scan (Semgrep)",
  dependencies: "Dependency check",
  egress_deny: "No outbound network access",
  ARCHITECTURE_CONFORMANCE: "Architecture rules",
  TEST_PLAN: "Test plan",
  SAST: "Code scan",
  DEPENDENCY_AUDIT: "Dependency audit",
  WORKSPACE_ISOLATION: "Workspace isolation",
  NETWORK_RESTRICTION: "Network restriction",
  SAFE_TOOLS: "Only safe tools",
  NO_SELF_ESCALATION: "Cannot give itself more rights",
  L0: "read only",
  L1: "drafts",
  L2: "sandbox changes",
};

export function words(code: string): string {
  return WORDS[code] ?? code;
}

/** How far a mission is: its own phase, then that of the candidate it shows. */
export function missionPhase(mission: Schemas["MissionSummary"]): string {
  const whose = mission.champion_candidate_id ? "champion" : "last candidate";
  const work = mission.candidate_phase ? `${whose}: ${words(mission.candidate_phase).toLowerCase()}` : "no candidate yet";
  return `${words(mission.phase)}, ${work}`;
}

/** `failed_checks` to "Failed checks". */
export function label(field: string): string {
  const text = field.replaceAll("_", " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

const STATE: Record<ScenarioSummary["state"], string> = {
  DRAFT: "Draft",
  DISCOVERED: "Interview finished",
  SPECIFIED: "Summary recorded",
  BLUEPRINTED: "Design recorded",
  APPROVED: "Design approved",
  BUILDING: "Being built",
  BUILT: "Built",
  SANDBOX_TESTED: "Tested in the sandbox",
  SANDBOX_CERTIFIED: "Certified in the sandbox",
  ADMISSION_DOSSIER_READY: "Admission dossier ready",
};

const PROVENANCE: Record<string, string> = {
  ANSWERED: "You said",
  INFERRED: "Inferred - please check",
  DEFAULT: "Default - nobody chose it",
  MANUAL_EDIT: "Edited by a person",
  DOCUMENT: "From a document",
};

const KIND: Record<string, string> = {
  lifecycle: "history",
  "problem-statement": "problem description",
  discovery: "interview record",
  specification: "summary",
  "capability-resolution": "capability report",
  blueprint: "design",
  "integration-plan": "connection settings",
  "source-intake": "uploaded documents",
  "session-state": "saved session",
};

const LEVEL: Record<string, string> = {
  L0: "Level 0: read only",
  L1: "Level 1: preparing and drafting",
  L2: "Level 2: running in the sandbox",
};

const CHOICE: Record<string, string> = {
  INBOUND: "only reads from it",
  OUTBOUND: "only writes to it",
  BIDIRECTIONAL: "reads from it and writes to it",
  HUMAN: "a person",
  SYSTEM: "a system",
  AGENT: "a software agent",
};

export const stateWords = (state: ScenarioSummary["state"]) => STATE[state] ?? state;
export const provenanceWords = (source: string) => PROVENANCE[source] ?? source;
export const kindWords = (kind: string) => KIND[kind] ?? kind;
/** The direction of a connected system or the kind of an actor, in the words the service uses in a statement. */
export const choiceWords = (choice: string) => CHOICE[choice] ?? choice;
export const levelWords = (level: string) => LEVEL[level] ?? level;

export function who(principal: Principal): string {
  const kind = { HUMAN: "person", AGENT: "agent", SYSTEM: "system" }[principal.actor_kind];
  return `${principal.principal_id} (${kind})`;
}

/** A server timestamp in UTC, without the reader's locale changing it. */
export const when = (timestamp: string) => `${timestamp.slice(0, 16).replace("T", " ")} UTC`;
