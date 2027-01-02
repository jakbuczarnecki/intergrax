// Approve or reject one version: a typed reason, then a confirmation that repeats version and digest.
import { useState } from "react";
import { TextArea } from "../../components/TextArea";
import { approvalScreenTexts } from "../../language/catalog/screens/approvals";
import { useTexts } from "../../language/context";
import { ScreenError } from "../shared/screenError";
import { Button } from "../../components/Button";
import { useDraft } from "../shared/drafts";
import type { Action } from "../shared/hooks";
import type { Door } from "../shared/reads";
import type { ApprovalPackage } from "../shared/types";
import { readPackage } from "../shared/approvals";
import { isOpen } from "./reads";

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
  const t = useTexts(approvalScreenTexts);
  const text = reason.trim();
  const missing = !text ? t.giveReason : reason.length > LIMIT ? t.reasonTooLong(LIMIT) : undefined;

  function send(verdict: Verdict) {
    setAsked(undefined);
    action.run(async () => {
      const now = await readPackage(door, scenarioId, ref.version);
      if (now.artifact_ref.canonical_digest !== ref.canonical_digest || !isOpen(now)) {
        decided();
        throw new ScreenError("client.stale_version", (language) => approvalScreenTexts[language].stale, 409);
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
      return verdict === "approve" ? t.approved(ref.version) : t.rejected(ref.version);
    });
  }

  return (
    <section aria-label={t.decisionHeading} className="statement-group">
      <h2>{t.decisionHeading}</h2>
      <TextArea
        label={t.reason}
        rows={4}
        maxLength={LIMIT}
        value={reason}
        // The decision is final, so text written while it is being sent would belong to nothing.
        readOnly={action.busy}
        onChange={(typed) => {
          setReason(typed);
          setAsked(undefined);
        }}
      />
      <p>{t.final}</p>
      <Button disabledReason={missing} onClick={() => setAsked("approve")}>
        {t.approveVersion}
      </Button>
      <Button disabledReason={missing} onClick={() => setAsked("reject")}>
        {t.rejectVersion}
      </Button>
      {asked ? (
        <div role="group" aria-label={t.confirmRegion}>
          <p>
            {t.aboutTo} <strong>{t.verdict[asked]}</strong> {t.versionOfScenario(ref.version)}{" "}
            <code>{scenarioId}</code>. {t.digest} <code className="full-digest">{ref.canonical_digest}</code>
          </p>
          <p>{asked === "approve" ? t.approveAllows : t.rejectionFinal}</p>
          <p className="user-text">{t.yourReason(text)}</p>
          <Button onClick={() => send(asked)}>{t.confirm[asked]}</Button>
          <Button onClick={() => setAsked(undefined)}>{t.cancel}</Button>
        </div>
      ) : null}
    </section>
  );
}
