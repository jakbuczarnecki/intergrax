import { authTexts } from "../language/catalog/auth";
import { useTexts } from "../language/context";
import { Field } from "../components/Field";

export function TokenField({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  const t = useTexts(authTexts);
  return (
    <Field label={t.token}>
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
