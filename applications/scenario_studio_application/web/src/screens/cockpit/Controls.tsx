import { useState } from "react";
import { TextField } from "../../components/TextField";
import type { Scope } from "../shared/api";
import { Confirmed } from "./Confirmed";
import { sendMission, type MissionAddress, type MissionStatus } from "./requests";
import { MISSION_STATE, say } from "./words";

const CONTROLS = [
  {
    operation: "mission_pause",
    name: "Pause the mission",
    does: "Holds back every new step from the next check on. Work that was already let through is not undone.",
    undo: "Only by resuming, which the server refuses in this release.",
    confirm: "Yes, pause it",
  },
  {
    operation: "mission_stop",
    name: "Stop the mission",
    does: "Ends the mission. Work that was already let through is not undone, and the champion stays as it is.",
    undo: "No. A stopped mission is never resumed; the work continues only in a new mission.",
    confirm: "Yes, stop it for good",
  },
  {
    operation: "mission_revoke_grant",
    name: "Withdraw the grant",
    does: "Takes back the permission to work without a person and then pauses the mission if it is active. The server decides who may do this.",
    undo: "No. A withdrawn grant is never renewed.",
    confirm: "Yes, withdraw the grant",
  },
  {
    operation: "mission_resume",
    name: "Ask to resume the mission",
    does: "Asks the server to let a paused mission continue. Autonomous work is off in this release, so expect a refusal; it is shown here.",
    undo: "Yes, by pausing again.",
    confirm: "Send the request",
  },
] as const;

function answered(status: MissionStatus): string {
  const state = MISSION_STATE[status.state]?.label ?? status.state;
  // Without a stop code a person wrote the reason, so it is repeated as it is.
  const reason = status.reason && status.stop_code ? say(status.reason) : status.reason;
  return `The server answered: ${state}${reason ? `. Recorded reason: ${reason}` : ""}.`;
}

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
  return (
    <Confirmed
      name={control.name}
      does={control.does}
      undo={control.undo}
      confirm={control.confirm}
      disabledReason={reason.trim() ? undefined : "Write a reason first."}
      send={async () => {
        const status = await sendMission(scope, address, control.operation, reason.trim());
        onChanged();
        return answered(status);
      }}
    >
      <TextField
        label={`Reason (required): ${control.name.toLowerCase()}`}
        hint="It is stored in the mission record."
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
        <Control key={control.operation} control={control} {...props} />
      ))}
    </>
  );
}
