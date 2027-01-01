import type { Schemas } from "./api";
import { EFFECT, REUSE } from "./designWords";
import type { Principal, ScenarioSummary } from "./types";

// Business words for server codes. The code stays visible in a technical detail; no status is derived here. Every code has
// one wording: the named groups below are part of the whole list.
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

const LEVEL: Record<string, string> = {
  L0: "Level 0: read only",
  L1: "Level 1: preparing and drafting",
  L2: "Level 2: running in the sandbox",
};

export type CheckId = Schemas["QualificationCheck"]["check_id"];

const CHECK: Record<CheckId, string> = {
  "HO-1": "The delivered files match the approved design",
  "HO-2": "A person submitted the engineering request",
  "HO-3": "The build job is linked, not copied",
  "HO-4": "The package passes the architecture and security gates",
  "HO-5": "Failed and paused builds are shown as they are",
  "HO-6": "Merging the generated code stays a person's act",
  "HO-7": "The evidence names exact versions",
  ARCHITECTURE_CONFORMANCE: "Architecture rules",
  TEST_PLAN: "Test plan",
  SAST: "Code scan",
  DEPENDENCY_AUDIT: "Dependency audit",
  WORKSPACE_ISOLATION: "Workspace isolation",
  NETWORK_RESTRICTION: "Network restriction",
  SAFE_TOOLS: "Only safe tools",
  NO_SELF_ESCALATION: "Cannot give itself more rights",
};

/** Every check of a sandbox qualification, in the order a person goes through them. */
export const CHECK_IDS = Object.keys(CHECK) as CheckId[];

const ACTOR: Record<Principal["actor_kind"], string> = { HUMAN: "person", SYSTEM: "system", AGENT: "software agent" };

/** How the work of a mission is led: the name of each mode, and the one text that explains it. */
const MODE = {
  MANUAL: "Manual",
  ASSISTED: "Assisted",
  BOUNDED_AUTONOMOUS: "Bounded autonomous",
};

export const MODE_MEANS: Readonly<Record<keyof typeof MODE, string>> = {
  MANUAL: "A person starts every step.",
  ASSISTED: "The system proposes steps and a person starts them.",
  BOUNDED_AUTONOMOUS:
    "Off in this release: the service does not accept this mode, and no automatic mission step is delivered.",
};

/** What a connected system is replaced by, or not. */
export const INTEGRATION_KIND: Record<Schemas["IntegrationSetup"]["kind"], string> = {
  FIXTURE_ADAPTER: "Test fixture: invented data, not a real system",
  STUB_HTTP: "Test stub: answers like a system, is not one",
  LOCAL_VECTOR_STORE: "Local search store inside the sandbox",
  VENDOR_SANDBOX: "A vendor's test system, not the real one",
  LIVE_VENDOR: "A real system",
};

/** The kinds of document an upload may be. */
export const SOURCE_KIND: Readonly<Record<string, string>> = {
  TEXT: "Plain text",
  PDF: "PDF",
  CSV: "CSV",
  JSON: "JSON",
  API_SAMPLE: "API sample",
  SYNTHETIC_FIXTURE: "Synthetic test data",
  OTHER: "Other",
};

const ANSWER_KIND: Record<string, string> = {
  ANSWERED: "answered",
  SKIPPED: "skipped",
  INFERRED_CONFIRMED: "inferred statement confirmed",
  INFERRED_UNCONFIRMED: "inferred statement not confirmed",
};

/** Which way data goes between the scenario and a connected system. */
const DIRECTION = {
  INBOUND: "only reads from it",
  OUTBOUND: "only writes to it",
  BIDIRECTIONAL: "reads from it and writes to it",
};

export const answerKindWords = (kind: string) => ANSWER_KIND[kind] ?? kind;

/** How far the life of an agent of the design has come. */
const AGENT_STAGE: Record<Schemas["BlueprintAgent"]["lifecycle_state"], string> = {
  experimental: "Experimental",
  development: "In development",
  candidate: "Candidate for release",
  staging: "In staging",
};

/** What the service writes down as the reason of a step; a reason a person gave is shown as it was written. */
const REASON: Readonly<Record<string, string>> = {
  "opened from a problem statement": "the problem was described",
  "every discovery question is answered or asked": "the interview was finished",
  "specification stored": "the summary was saved",
  "new specification version": "a new version of the summary was saved",
  "blueprint stored": "the design was saved",
  "new blueprint version": "a new version of the design was saved",
  "a human approved the blueprint": "a person approved the design",
  "a human approved a new blueprint version": "a person approved a new version of the design",
  "engineering submission accepted": "the build request was accepted",
  "delegated engineering submission accepted": "the build request handed on by the mission was accepted",
  "agentic engineering submission accepted": "the build request for agent engineering was accepted",
  "delivery verified": "the delivered package was checked",
  "engineering job failed": "the build failed",
  "recorded sandbox run evaluated": "a sandbox run was evaluated",
  "an independent human certified the sandbox qualification": "an independent person certified the sandbox qualification",
  "a human released the dossier for export": "a person released the dossier for export",
};

export const reasonWords = (reason: string) => (Object.hasOwn(REASON, reason) ? REASON[reason] : undefined) ?? reason;

const WORDS: Record<string, string> = {
  ...STATE,
  ...REUSE,
  ...Object.fromEntries(EFFECT),
  ...SOURCE_KIND,
  ...DIRECTION,
  ...ANSWER_KIND,
  ...AGENT_STAGE,
  ...MODE,
  ...INTEGRATION_KIND,
  ...PROVENANCE,
  ...LEVEL,
  ...CHECK,
  APPROVED: "Approved",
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
  AUTOMATED: "Automatic",
  HUMAN: label(ACTOR.HUMAN),
  SYSTEM: label(ACTOR.SYSTEM),
  AGENT: label(ACTOR.AGENT),
  ADDED: "Added",
  CHANGED: "Changed",
  REMOVED: "Removed",
  ESTIMATE: "Estimate",
  MEASURED: "Measured",
  OPERATOR_PROVIDED: "Stated by a person",
  ESTIMATED: "Estimated",
  CURRENT: "Covers the current version",
  SUPERSEDED: "Covers an older version only",
  UNVERIFIED: "Not confirmed by the decision record",
  BLUEPRINT_APPROVAL: "Approval of the design",
  SANDBOX_CERTIFICATION: "Sandbox certification",
  DOSSIER_EXPORT: "Approval to export the dossier",
  SEMANTIC_MAPPING_APPROVAL: "Approval of the data mapping",
  SANDBOX_ONLY: "Sandbox only",
  STUDIO: "Scenario Studio",
  CLI: "the command line",
  MCP: "an assistant (MCP)",
  IDE: "the code editor (IDE)",
  PUBLIC: "Public",
  INTERNAL: "Internal",
  CONFIDENTIAL: "Confidential",
  RESTRICTED: "Restricted",
  SYNTHETIC_LAB: "Invented data for tests",
  DISCOVERY_ONLY: "Only to understand the problem",
  FIXTURE_ONLY: "Only as test data",
  READ_ONLY_SNAPSHOT: "As a read-only copy",
  PENDING: "Waiting",
  SCAN_PASS: "Scan passed",
  SCAN_FAIL: "Scan failed",
  QUARANTINED: "Held in quarantine, not used",
  VALID: "Valid",
  INVALID: "Not valid",
  NOT_RECORDED: "Not recorded",
  PROPOSED: "Proposed",
  INVALID_REPLY: "The reply could not be used",
  START: "Start",
  ANSWER: "Answer",
  DESCRIBE: "Describe",
  DISCOVER: "Discover",
  UNDERSTAND: "Understand",
  DESIGN: "Design",
  CONFIGURE: "Configure",
  APPROVE: "Approve",
  BUILD: "Build",
  TEST: "Test",
  RUN: "Run",
  PRESENT: "Present",
  IMPROVE: "Improve",
  ACCEPTED_FOR_IMPLEMENTATION: "Accepted to be built",
  IMPLEMENTATION_INITIALIZED: "Work on the code has started",
  EXECUTABLE: "Can be run",
  VERIFIED: "Checked",
  BUSINESS_RULE: "Rule",
  DECISION_POINT: "Decision",
  OUTPUT: "Output",
  INPUT: "Input",
  INTEGRATION: "Connected system",
  RESPONSE_TIME: "Response time target",
  VOLUME: "Expected volume",
  ACTOR: "Person or system",
  REUSE: "Reused platform part",
  NEEDS_NEW_ENGINEERING: "Needs new code",
  NOT_BOUND_YET: "Nothing carries it out yet",
  NOT_RECORDED_BY_DESIGN: "The design does not record it",
  DECIDED_WITHOUT_PERSON: "Decided without a person",
  SENT_TO_PERSON: "Sent to a person",
  REFUSED: "Refused",
  POLICY: "a policy",
  ENVIRONMENT: "the environment of the run",
  DOMAIN_JOB_NOT_IMPLEMENTED: "The business step is not built yet, so nothing was decided",
  RUN_BUDGET_EXHAUSTED: "The limit of the run was used up before this case ended",
  SCAFFOLD_NOT_A_POC: "A scaffold, not a working proof of concept",
  IN_PROGRESS: "In progress",
  ORACLE_COMPARISON: "Compared with the expected answer",
  CASE_EXECUTION: "How the case ran",
  RUN_OBSERVATION: "What was seen during the run",
  RUN_BLOCK: "The run was blocked",
  EVIDENCE: "Recorded evidence",
  LAB: "Sandbox (LAB) with invented data",
  PRODUCTION: "Production",
  DENY_ALL: "No outbound network access",
  ALLOWLIST: "Only the listed addresses",
  NOT_QUALIFIED: "Not qualified for production",
  QUALIFIED_ELSEWHERE: "Qualified for production elsewhere",
  REFERENCE: "Reference scenario",
  SYNTHETIC: "Invented data",
  SEALED: "Sealed test set",
  SANITIZED: "Data with personal details removed",
  CLIENT: "Customer data",
  L3: "Level 3: acting in production",
  ACTIVE: "Active",
  PAUSED: "Paused",
  STOPPED: "Stopped for good",
  BOUND_REACHED: "Ended at a limit",
  ESCALATED: "Waiting for a person",
  ACCEPTANCE_MET: "All success checks met",
  REVOKED: "Withdrawn",
  EXPIRED: "Expired",
  DEADLINE_PASSED: "Past the mission deadline",
  OPEN: "Not settled yet",
  SETTLED: "Settled",
  UNMEASURED: "Not measured",
  HIGHER_IS_BETTER: "Higher is better",
  LOWER_IS_BETTER: "Lower is better",
  CW_WRITE: "Write to the shared workspace",
  SANDBOX_RUN: "Sandbox run",
  SEF_JOB_SANDBOX: "Engineering job in the sandbox",
  FIRST_CHAMPION: "The mission has its first champion",
  CHAMPION_REPLACED: "The champion was replaced",
  CHAMPION_KEPT: "The champion stays",
  NO_CHAMPION: "No candidate may be the champion",
  ELIGIBLE: "May be the champion",
  DISQUALIFIED: "Ruled out",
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
  KEY_MISSING: "The key is missing on the host",
  DEPENDENCY_MISSING: "The host lacks the software of the provider",
  AUTHENTICATION: "The provider refused the key",
  PERMISSION: "The key may not use this model",
  MODEL_NOT_FOUND: "The provider has no such model",
  CONNECTION: "The provider could not be reached",
  TIMEOUT: "No answer in time",
  RATE_LIMIT: "The provider limits the calls",
  QUOTA_EXHAUSTED: "The quota of the provider account is used up",
  OVERLOADED: "The provider is overloaded",
  SERVER_ERROR: "The provider failed",
  INVALID_REQUEST: "The provider refused the request",
  UNKNOWN: "Unknown cause",
  DISCOVERY: "Interview",
  CONFIGURATION: "Chosen in the Studio",
  HOST_ENVIRONMENT: "Set on the host",
  CONNECTION_SET: "Provider stored",
  CONNECTION_REMOVED: "Provider removed",
  PURPOSE_ASSIGNED: "Models assigned",
  PURPOSE_UNASSIGNED: "Assignment removed",
  NOT_MEASURED: "Not measured",
  SET_CONNECTION: "Store a provider",
  REMOVE_CONNECTION: "Remove a provider",
  ASSIGN: "Assign models",
  UNASSIGN: "Remove the assignment",
  CUSTOMER_SANDBOX: "Customer test environment",
  SHADOW: "Alongside the real process, without effect",
};

/** Every code of the contract that has words here: none of them belongs in the text a person reads. */
export const contractCodes = (): string[] => Object.keys(WORDS);

export function words(code: string): string {
  return (Object.hasOwn(WORDS, code) ? WORDS[code] : undefined) ?? code;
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

const KIND: Record<string, string> = {
  lifecycle: "history",
  "problem-statement": "problem description",
  discovery: "interview record",
  specification: "summary",
  "capability-resolution": "capability report",
  blueprint: "design",
  "test-plan": "test plan",
  "sandbox-run": "sandbox run",
  "engineering-job": "build job",
  "safety-report": "safety report",
  "evaluation-report": "evaluation report",
  "run-report": "run report",
  "value-report": "value report",
  "admission-dossier": "admission dossier",
  "integration-plan": "connection settings",
  "source-intake": "uploaded documents",
  "session-state": "saved session",
};

const CHOICE: Record<string, string> = {
  ...DIRECTION,
  HUMAN: `a ${ACTOR.HUMAN}`,
  SYSTEM: `a ${ACTOR.SYSTEM}`,
  AGENT: `a ${ACTOR.AGENT}`,
};

export const stateWords = (state: ScenarioSummary["state"]) => STATE[state] ?? state;
export const provenanceWords = (source: string) => PROVENANCE[source] ?? source;
/** The result of one check of a qualification: what blocks it is the check, not the scenario. */
export const checkStatusWords = (status: Schemas["QualificationCheck"]["status"]) =>
  status === "BLOCKED" ? "Could not be checked" : words(status);
export const kindWords = (kind: string) => KIND[kind] ?? kind;
/** The direction of a connected system or the kind of an actor, in the words the service uses in a statement. */
export const choiceWords = (choice: string) => CHOICE[choice] ?? choice;
export const levelWords = (level: string) => LEVEL[level] ?? level;

export function who(principal: Principal): string {
  return `${principal.principal_id} (${ACTOR[principal.actor_kind]})`;
}

/** The version of the design a run executed. */
export const designVersion = (version: number | null) =>
  version === null ? "design version not recorded" : `design version ${version}`;

/** A server timestamp in UTC, without the reader's locale changing it. */
export const when = (timestamp: string) => `${timestamp.slice(0, 16).replace("T", " ")} UTC`;
