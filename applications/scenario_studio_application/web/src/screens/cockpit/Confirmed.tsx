// A control that says what it does and asks before it is sent. The answer or refusal of the server stands next to it.
import { useState, type ReactNode } from "react";
import { Button } from "../../components/Button";
import { Dialog } from "../../components/Dialog";
import { StatusChip } from "../../components/StatusChip";
import { useAction } from "../shared/hooks";
import { ActionFeedback } from "../shared/parts";

export const NotProduction = () => <StatusChip tone="warning" label="SANDBOX / NOT PRODUCTION" />;

export function Confirmed({
  name,
  does,
  undo,
  confirm,
  disabledReason,
  children,
  send,
}: {
  name: string;
  does: string;
  /** Whether and how it can be undone. */
  undo: string;
  confirm: string;
  disabledReason?: string | undefined;
  /** The input the request needs. */
  children?: ReactNode;
  /** Resolves to the text of the server's answer. */
  send: () => Promise<string>;
}) {
  const [asking, setAsking] = useState(false);
  const action = useAction();
  return (
    <section aria-label={name}>
      <h3>{name}</h3>
      <p>{does}</p>
      <p>
        <strong>Can it be undone?</strong> {undo}
      </p>
      {children}
      <Button
        authority="L2"
        disabledReason={action.busy ? "The request is on its way." : disabledReason}
        onClick={() => setAsking(true)}
      >
        {name}
      </Button>
      <Dialog open={asking} title={`${name}?`} onClose={() => setAsking(false)}>
        <p>
          <NotProduction />
        </p>
        <p>{does}</p>
        <p>
          <strong>Can it be undone?</strong> {undo}
        </p>
        <Button
          onClick={() => {
            setAsking(false);
            action.run(send);
          }}
        >
          {confirm}
        </Button>
      </Dialog>
      <ActionFeedback action={action} />
    </section>
  );
}
