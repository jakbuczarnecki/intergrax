// Words for the states of a mission and its grant; the codes are in `shared/serverCodes`. No state is derived here.
import type { Tone } from "../../components/StatusChip";
import { codeText, serverCodes } from "../shared/serverCodes";
import type { GrantStatus, MissionStatus } from "./requests";

export const MISSION_STATE: Record<MissionStatus["state"], { tone: Tone; label: string }> = {
  ACTIVE: { tone: "ok", label: "Active" },
  PAUSED: { tone: "warning", label: "Paused" },
  STOPPED: { tone: "danger", label: "Stopped for good" },
  BOUND_REACHED: { tone: "warning", label: "Ended at a limit" },
  ESCALATED: { tone: "warning", label: "Waiting for a person" },
  ACCEPTANCE_MET: { tone: "ok", label: "All success checks met" },
};

export const GRANT_STATE: Record<GrantStatus["state"], { tone: Tone; label: string }> = {
  ACTIVE: { tone: "ok", label: "In force" },
  REVOKED: { tone: "danger", label: "Withdrawn" },
  EXPIRED: { tone: "warning", label: "Expired" },
  DEADLINE_PASSED: { tone: "warning", label: "Past the mission deadline" },
};

/** The codes that have words, for a mission and for everything else the server codes. */
export const missionCodes = serverCodes;

export const say = codeText;
