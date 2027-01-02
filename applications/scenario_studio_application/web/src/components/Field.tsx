import { componentTexts } from "../language/catalog/components";
import { useTexts } from "../language/context";
import { useId, type ReactNode } from "react";

export interface ControlProps {
  id: string;
  "aria-describedby": string | undefined;
  "aria-invalid": boolean | undefined;
}

export type FieldProps = Omit<Props, "children">;

interface Props {
  label: string;
  hint?: string | undefined;
  /** "Why is this asked?" (UX DP-3). */
  why?: string | undefined;
  /** Message of a refusal and the JSON Pointer it names. */
  error?: { message: string; pointer?: string } | undefined;
  children: (control: ControlProps) => ReactNode;
}

export function Field({ label, hint, why, error, children }: Props) {
  const t = useTexts(componentTexts);
  const id = useId();
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  const describedBy = [hint ? hintId : "", error ? errorId : ""].filter(Boolean).join(" ");
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      {hint ? (
        <span id={hintId} className="muted">
          {hint}
        </span>
      ) : null}
      {children({ id, "aria-describedby": describedBy || undefined, "aria-invalid": error ? true : undefined })}
      {error ? (
        <span id={errorId} className="tone-danger">
          {t.error(error.message)}
          {error.pointer ? <code> {error.pointer}</code> : null}
        </span>
      ) : null}
      {why ? (
        <details>
          <summary>{t.why}</summary>
          <p>{why}</p>
        </details>
      ) : null}
    </div>
  );
}
