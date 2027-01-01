import { Field, type FieldProps } from "./Field";

type Props = FieldProps & {
  accept?: string;
  onFile: (file: File | undefined) => void;
};

export function FileField({ label, hint, why, error, onFile, ...input }: Props) {
  return (
    <Field label={label} hint={hint} why={why} error={error}>
      {(control) => <input {...control} {...input} type="file" onChange={(event) => onFile(event.target.files?.[0])} />}
    </Field>
  );
}
