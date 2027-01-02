import { useState } from "react";
import { TextField } from "../../components/TextField";
import type { Scope } from "../shared/api";
import { Confirmed } from "./Confirmed";
import { sendMission, type MissionAddress, type MissionStatus } from "./requests";
import { useMissionWords } from "./words";
import { useTexts } from "../../language/context";
import { cockpitScreenTexts } from "../../language/catalog/screens/cockpit";

const CONTROLS = ["mission_pause", "mission_stop", "mission_revoke_grant", "mission_resume"] as const;

function Control({
  scope,
  address,
  control,
  onChanged,
}: {
  scope: Scope;
  address: MissionAddress;
  control: (typeof CONTROLS)[number];
  onChanged: () => void;
}) {
  const [reason, setReason] = useState("");
  const t = useTexts(cockpitScreenTexts);
  const { say, missionState } = useMissionWords();
  const texts = t.control[control];
  function answered(status: MissionStatus): string {
    const state = missionState[status.state]?.label ?? say(status.state);
    // Without a stop code a person wrote the reason, so it is repeated as it is.
    const recorded = status.reason && status.stop_code ? say(status.reason) : status.reason;
    return t.answered(state, recorded ?? null);
  }
  return (
    <Confirmed
      name={texts.name}
      does={texts.does}
      undo={texts.undo}
      confirm={texts.confirm}
      disabledReason={reason.trim() ? undefined : t.reasonFirst}
      send={async () => {
        const status = await sendMission(scope, address, control, reason.trim());
        onChanged();
        return answered(status);
      }}
    >
      <TextField
        label={texts.reason}
        hint={t.reasonHint}
        type="text"
        maxLength={500}
        value={reason}
        onChange={setReason}
      />
    </Confirmed>
  );
}

/** One action per control, so a request that hangs never keeps a person from stopping the mission. */
export function Controls(props: { scope: Scope; address: MissionAddress; onChanged: () => void }) {
  return (
    <>
      {CONTROLS.map((control) => (
        <Control key={control} control={control} {...props} />
      ))}
    </>
  );
}
