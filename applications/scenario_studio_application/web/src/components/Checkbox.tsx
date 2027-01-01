import type { ReactNode } from "react";
import { Field, type FieldProps } from "./Field";

interface Props {
  checked: boolean;
  onChange: (checked: boolean) => void;
}

/** A box inside its own label; `children` is the label text. */
export function Checkbox({ checked, onChange, className, children }: Props & { className?: string; children: ReactNode }) {
  return (
    <label className={className}>
      <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
      {children}
    </label>
  );
}

/** A yes/no value laid out like the other fields of a form. */
export function FlagField({ label, hint, why, error, checked, onChange }: FieldProps & Props) {
  return (
    <Field label={label} hint={hint} why={why} error={error}>
      {(control) => (
        <input {...control} type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
      )}
    </Field>
  );
}
