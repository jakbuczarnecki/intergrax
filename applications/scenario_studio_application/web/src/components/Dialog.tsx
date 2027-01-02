import { componentTexts } from "../language/catalog/components";
import { useTexts } from "../language/context";
import { useEffect, useId, useRef, type ReactNode } from "react";

interface Props {
  open: boolean;
  title: string;
  onClose: () => void;
  children: ReactNode;
}

/**
 * The native modal dialog: it traps focus, closes on Escape and returns focus.
 * It opens on its first field or on its title, never on a button: a second Enter must not decide.
 */
export function Dialog({ open, title, onClose, children }: Props) {
  const t = useTexts(componentTexts);
  const ref = useRef<HTMLDialogElement>(null);
  const titleRef = useRef<HTMLHeadingElement>(null);
  const titleId = useId();

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog || !open) {
      return;
    }
    dialog.showModal();
    if (!dialog.contains(document.activeElement) || document.activeElement instanceof HTMLButtonElement) {
      titleRef.current?.focus();
    }
    return () => dialog.close();
  }, [open]);

  if (!open) {
    return null;
  }
  return (
    <dialog
      ref={ref}
      aria-labelledby={titleId}
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
    >
      <h2 id={titleId} ref={titleRef} tabIndex={-1}>{title}</h2>
      {children}
      <button type="button" className="button" onClick={onClose}>
        {t.close}
      </button>
    </dialog>
  );
}
