import type { InputHTMLAttributes } from "react";
import { Field, type FieldProps } from "./Field";

type Props = FieldProps &
  Pick<InputHTMLAttributes<HTMLInputElement>, "inputMode" | "autoFocus" | "autoComplete" | "maxLength" | "readOnly"> & {
    type?: "text" | "number" | "date" | undefined;
    value: string;
    onChange: (value: string) => void;
  };

export function TextField({ label, hint, why, error, value, onChange, ...input }: Props) {
  return (
    <Field label={label} hint={hint} why={why} error={error}>
      {(control) => <input {...control} {...input} value={value} onChange={(event) => onChange(event.target.value)} />}
    </Field>
  );
}
