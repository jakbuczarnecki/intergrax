// Business words for the codes of API v1. A code without words is shown as it is.
import type { Principal, ScenarioSummary } from "./types";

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
