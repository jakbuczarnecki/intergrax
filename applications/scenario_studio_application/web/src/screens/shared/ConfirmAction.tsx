// An action that is sent only after the person has read, in a dialog, what it does.
import { useState, type ReactNode } from "react";
import { Button, type Authority } from "../../components/Button";
import { Dialog } from "../../components/Dialog";

interface Props {
  label: string;
  authority: Authority;
  title: string;
  /** The button of the dialog that sends the action. */
  confirm: string;
  disabledReason?: string | undefined;
  onConfirm: () => void;
  children: ReactNode;
}

export function ConfirmAction({ label, authority, title, confirm, disabledReason, onConfirm, children }: Props) {
  const [asking, setAsking] = useState(false);
  return (
    <>
      <Button authority={authority} disabledReason={disabledReason} onClick={() => setAsking(true)}>
        {label}
      </Button>
      <Dialog open={asking} title={title} onClose={() => setAsking(false)}>
        {children}
        <p>
          <Button
            authority={authority}
            disabledReason={disabledReason}
            onClick={() => {
              setAsking(false);
              onConfirm();
            }}
          >
            {confirm}
          </Button>
        </p>
      </Dialog>
    </>
  );
}
