// Approval of one exact version: a typed reason, then a confirmation that repeats version and digest.
import { useState } from "react";
import { Button } from "../../components/Button";
import { Dialog } from "../../components/Dialog";
import { TextArea } from "../../components/TextArea";
import { partTexts } from "../../language/catalog/parts";
import { useTexts } from "../../language/context";
import { useDraft } from "./drafts";
import type { Action } from "./hooks";

const LIMIT = 2000;

interface Props {
  version: number;
  digest: string;
  /** Names the record, so that a reason typed for one version is never sent for another. */
  draftKey: string;
  action: Action;
  /** Sends the approval and returns what to say about it. */
  approve: (reason: string) => Promise<string>;
}

export function VersionApproval({ version, digest, draftKey, action, approve }: Props) {
  const t = useTexts(partTexts).approve;
  const [reason, setReason, clearReason] = useDraft(`approval:${draftKey}:${digest}`, "");
  const [asked, setAsked] = useState(false);
  const text = reason.trim();
  const missing = !text ? t.reasonMissing : reason.length > LIMIT ? t.reasonTooLong(LIMIT) : undefined;

  function confirm() {
    setAsked(false);
    action.run(async () => {
      const said = await approve(text);
      clearReason();
      return said;
    });
  }

  return (
    <section aria-label={t.button(version)}>
      <p>{t.binds(version)}</p>
      <p>
        <code className="full-digest">{digest}</code>
      </p>
      <TextArea
        label={t.reason}
        rows={3}
        maxLength={LIMIT}
        value={reason}
        readOnly={action.busy}
        onChange={(typed) => {
          setReason(typed);
          setAsked(false);
        }}
      />
      <p>{t.final}</p>
      <Button authority="L2" disabledReason={missing} onClick={() => setAsked(true)}>
        {t.button(version)}
      </Button>
      <Dialog open={asked} title={t.confirmTitle(version)} onClose={() => setAsked(false)}>
        <p>{t.confirmText}</p>
        <p>
          <code className="full-digest">{digest}</code>
        </p>
        <Button onClick={confirm}>{t.confirm}</Button>
      </Dialog>
    </section>
  );
}
