// Words for the states of a mission and its grant; the codes are in `shared/serverCodes`. No state is derived here.
import type { Tone } from "../../components/StatusChip";
import { useTexts } from "../../language/context";
import { cockpitScreenTexts } from "../../language/catalog/screens/cockpit";
import { codeText, serverCodes, useCodes } from "../shared/serverCodes";
import type { GrantStatus, MissionStatus } from "./requests";

const MISSION_TONE: Record<MissionStatus["state"], Tone> = {
  ACTIVE: "ok",
  PAUSED: "warning",
  STOPPED: "danger",
  BOUND_REACHED: "warning",
  ESCALATED: "warning",
  ACCEPTANCE_MET: "ok",
};

const GRANT_TONE: Record<GrantStatus["state"], Tone> = {
  ACTIVE: "ok",
  REVOKED: "danger",
  EXPIRED: "warning",
  DEADLINE_PASSED: "warning",
};

/** The label and tone of each state, in the chosen language. */
export function useMissionWords() {
  const t = useTexts(cockpitScreenTexts);
  const { codeText: say } = useCodes();
  const chips = <K extends string>(tones: Record<K, Tone>, labels: Readonly<Record<K, string>>) =>
    Object.fromEntries(
      (Object.keys(tones) as K[]).map((state) => [state, { tone: tones[state], label: labels[state] }]),
    ) as Record<K, { tone: Tone; label: string } | undefined>;
  return { say, missionState: chips(MISSION_TONE, t.missionState), grantState: chips(GRANT_TONE, t.grantState) };
}

/** The codes that have words, for a mission and for everything else the server codes. */
export const missionCodes = serverCodes;

export const say = codeText;
