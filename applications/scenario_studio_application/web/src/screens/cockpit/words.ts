// Words for the codes of a mission. A code without words is shown as it is; no state is derived here.
import type { Tone } from "../../components/StatusChip";
import { words } from "../shared/words";
import type { GrantStatus, MissionStatus } from "./requests";

export const MISSION_STATE: Record<MissionStatus["state"], { tone: Tone; label: string }> = {
  ACTIVE: { tone: "ok", label: "Active" },
  PAUSED: { tone: "warning", label: "Paused" },
  STOPPED: { tone: "danger", label: "Stopped for good" },
  BOUND_REACHED: { tone: "warning", label: "Ended at a limit" },
  ESCALATED: { tone: "warning", label: "Waiting for a person" },
  ACCEPTANCE_MET: { tone: "ok", label: "Acceptance criteria met" },
};

export const GRANT_STATE: Record<GrantStatus["state"], { tone: Tone; label: string }> = {
  ACTIVE: { tone: "ok", label: "In force" },
  REVOKED: { tone: "danger", label: "Withdrawn" },
  EXPIRED: { tone: "warning", label: "Expired" },
  DEADLINE_PASSED: { tone: "warning", label: "Past the mission deadline" },
};

const WORDS: Record<string, string> = {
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
  MANUAL: "Manual",
  ASSISTED: "Assisted",
  BOUNDED_AUTONOMOUS: "Bounded autonomous",
  "STOP-OK": "The acceptance criteria are met",
  "STOP-BUDGET": "A budget limit was reached",
  "STOP-SAFE": "A safety check stopped it",
  "STOP-STAGNATE": "No progress for the allowed number of rounds",
  "STOP-REVOKE": "The grant was withdrawn",
  "STOP-SCOPE": "The next step was outside the grant",
  CW_WRITE: "Write to the shared workspace",
  SANDBOX_RUN: "Sandbox run",
  SEF_JOB_SANDBOX: "Engineering job in the sandbox",
  FIRST_CHAMPION: "The mission has its first champion",
  CHAMPION_REPLACED: "The champion was replaced",
  CHAMPION_KEPT: "The champion stays",
  NO_CHAMPION: "No candidate may be the champion",
  ELIGIBLE: "May be the champion",
  DISQUALIFIED: "Ruled out",
  security_regression: "Security is worse than in the champion",
  policy_regression: "Policy results are worse than in the champion",
  safety_gates_rejected: "The safety checks rejected it",
  safety_missing: "No safety report",
  verdict_missing: "No business verdict",
  verdict_fail: "The business result failed",
  verdict_not_pass: "The business result is not a pass",
  run_not_passed: "The code run did not pass",
  grant_revoked: "The grant was withdrawn",
};

export const say = (code: string) => WORDS[code] ?? words(code);
