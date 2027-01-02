// A control that says what it does and asks before it is sent. The answer or refusal of the server stands next to it.
import { useState, type ReactNode } from "react";
import { Button } from "../../components/Button";
import { Dialog } from "../../components/Dialog";
import { StatusChip } from "../../components/StatusChip";
import { useAction } from "../shared/hooks";
import { ActionFeedback } from "../shared/parts";
import { useTexts } from "../../language/context";
import { cockpitScreenTexts } from "../../language/catalog/screens/cockpit";

export function NotProduction() {
  const t = useTexts(cockpitScreenTexts);
  return <StatusChip tone="warning" label={t.notProduction} />;
}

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
  const t = useTexts(cockpitScreenTexts);
  return (
    <section aria-label={name}>
      <h3>{name}</h3>
      <p>{does}</p>
      <p>
        <strong>{t.canBeUndone}</strong> {undo}
      </p>
      {children}
      <Button
        authority="L2"
        disabledReason={action.busy ? t.onItsWay : disabledReason}
        onClick={() => setAsking(true)}
      >
        {name}
      </Button>
      <Dialog open={asking} title={t.ask(name)} onClose={() => setAsking(false)}>
        <p>
          <NotProduction />
        </p>
        <p>{does}</p>
        <p>
          <strong>{t.canBeUndone}</strong> {undo}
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
