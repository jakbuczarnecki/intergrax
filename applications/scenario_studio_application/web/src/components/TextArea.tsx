import type { TextareaHTMLAttributes } from "react";
import { Field, type FieldProps } from "./Field";

type Props = FieldProps &
  Pick<TextareaHTMLAttributes<HTMLTextAreaElement>, "rows" | "maxLength" | "readOnly"> & {
    value: string;
    onChange: (value: string) => void;
  };

export function TextArea({ label, hint, why, error, value, onChange, ...area }: Props) {
  return (
    <Field label={label} hint={hint} why={why} error={error}>
      {(control) => <textarea {...control} {...area} value={value} onChange={(event) => onChange(event.target.value)} />}
    </Field>
  );
}
