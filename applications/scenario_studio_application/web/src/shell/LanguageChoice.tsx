import { SelectField } from "../components/SelectField";
import { shellTexts } from "../language/catalog/shell";
import { useLanguage, useTexts } from "../language/context";
import { LANGUAGE_NAMES } from "../language/catalog/languages";
import { isLanguage, LANGUAGES } from "../language/language";

/** The person chooses the language of the interface; records and requests do not depend on it. */
export function LanguageChoice() {
  const { language, choose } = useLanguage();
  const t = useTexts(shellTexts);
  return (
    <SelectField
      label={t.language}
      value={language}
      options={LANGUAGES.map((key) => [key, LANGUAGE_NAMES[key]] as const)}
      onChange={(value) => {
        if (isLanguage(value)) {
          choose(value);
        }
      }}
    />
  );
}
