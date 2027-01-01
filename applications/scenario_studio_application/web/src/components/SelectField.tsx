import type { SelectHTMLAttributes } from "react";
import { Field, type FieldProps } from "./Field";

/** Value and visible text of one choice. */
export type Option = readonly [value: string, text: string];

type Props = FieldProps &
  Pick<SelectHTMLAttributes<HTMLSelectElement>, "autoFocus" | "disabled"> & {
    value: string | undefined;
    options: readonly Option[];
    onChange: (value: string) => void;
  };

export function SelectField({ label, hint, why, error, options, onChange, ...select }: Props) {
  return (
    <Field label={label} hint={hint} why={why} error={error}>
      {(control) => (
        <select {...control} {...select} onChange={(event) => onChange(event.target.value)}>
          {options.map(([key, text]) => (
            <option key={key} value={key}>
              {text}
            </option>
          ))}
        </select>
      )}
    </Field>
  );
}
