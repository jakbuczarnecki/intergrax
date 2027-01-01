// Approve or reject one version: a typed reason, then a confirmation that repeats version and digest.
import { useState } from "react";
import { SfxError } from "../../api/errors";
import { Button } from "../../components/Button";
import { useDraft } from "../common-c/drafts";
import type { Action } from "../common-c/parts";
import type { Door } from "../common-c/reads";
import type { ApprovalPackage } from "../common-c/types";
import { isOpen, readPackage } from "./reads";

const LIMIT = 2000;
type Verdict = "approve" | "reject";

interface Props {
  door: Door;
  pack: ApprovalPackage;
  action: Action;
  decided: () => void;
}

export function Decide({ door, pack, action, decided }: Props) {
  const { artifact_ref: ref, scenario_id: scenarioId } = pack;
  const [reason, setReason, clearReason] = useDraft(`decision:${scenarioId}:${ref.canonical_digest}`, "");
  const [asked, setAsked] = useState<Verdict>();
  const text = reason.trim();
  const missing = !text
    ? "Give a reason first."
    : reason.length > LIMIT
      ? `The reason may have ${LIMIT} characters at most.`
      : undefined;

  function send(verdict: Verdict) {
    setAsked(undefined);
    action.run(async () => {
      const now = await readPackage(door, scenarioId, ref.version);
      if (now.artifact_ref.canonical_digest !== ref.canonical_digest || !isOpen(now)) {
        decided();
        throw new SfxError(
          "client.stale_version",
          "This version changed or was decided after the page was loaded. Nothing was sent.",
          409,
        );
      }
      await door.client.call(
        verdict === "approve" ? "approve_blueprint" : "reject_blueprint",
        {
          workspace_id: door.workspace,
          scenario_id: scenarioId,
          blueprint_ref: ref,
          reviewed_digest: ref.canonical_digest,
          decision_proposal: null,
          reason: text,
        },
        { workspace: door.workspace },
      );
      clearReason();
      decided();
      return verdict === "approve"
        ? `Version ${ref.version} is approved for the sandbox.`
        : `Version ${ref.version} is rejected. The rejection is final for this version.`;
    });
  }

  return (
    <section aria-label="Your decision" className="statement-group">
      <h2>Your decision</h2>
      <div className="field">
        <label htmlFor="decision-reason">Reason (required)</label>
        <textarea
          id="decision-reason"
          rows={4}
          maxLength={LIMIT}
          value={reason}
          // The decision is final, so text written while it is being sent would belong to nothing.
          readOnly={action.busy}
          onChange={(event) => {
            setReason(event.target.value);
            setAsked(undefined);
          }}
        />
      </div>
      <p>
        A decision is final for this version: it can be decided once and not taken back. A changed design is a new
        version and gets its own decision.
      </p>
      <Button disabledReason={missing} onClick={() => setAsked("approve")}>
        Approve this version
      </Button>
      <Button disabledReason={missing} onClick={() => setAsked("reject")}>
        Reject this version
      </Button>
      {asked ? (
        <div role="group" aria-label="Confirm your decision">
          <p>
            You are about to <strong>{asked}</strong> design version {ref.version} of scenario{" "}
            <code>{scenarioId}</code>. Digest <code className="full-digest">{ref.canonical_digest}</code>
          </p>
          <p>
            {asked === "approve"
              ? "This allows building and testing this version in the sandbox only."
              : "A rejection is final for this version. A changed design needs a new version."}
          </p>
          <p className="user-text">Your reason, as it will be recorded: {text}</p>
          <Button onClick={() => send(asked)}>{asked === "approve" ? "Confirm approval" : "Confirm rejection"}</Button>
          <Button onClick={() => setAsked(undefined)}>Cancel</Button>
        </div>
      ) : null}
    </section>
  );
}
