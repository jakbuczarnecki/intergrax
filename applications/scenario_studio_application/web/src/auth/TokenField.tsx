import { Field } from "../components/Field";

export function TokenField({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  return (
    <Field label="Access token">
      {(control) => (
        <input
          {...control}
          type="password"
          autoComplete="off"
          spellCheck={false}
          value={value}
          onChange={(event) => onChange(event.target.value)}
        />
      )}
    </Field>
  );
}
