// What the server wrote in a string field, shown in words; a code without words stays in the technical detail.
// Never for what a person wrote: a reason of one word, such as "scope", would read as a code.
import { useLanguage } from "../../language/context";
import { SOURCE_LANGUAGE } from "../../language/language";
import { Tech } from "./parts";
import { looksLikeCode, useCodes } from "./serverCodes";
import { ServiceSentence } from "./ServiceSentence";
import { refusalWords } from "./serviceWords";

/** `codeOnly`: the field holds a code and never a sentence, so a value without words is always a technical detail. */
export function ServerCode({ value, codeOnly = false }: { value: string; codeOnly?: boolean }) {
  const { codeWords, UNKNOWN_CODE } = useCodes();
  const { language } = useLanguage();
  const named = codeWords(value) ?? (language === SOURCE_LANGUAGE ? undefined : refusalWords(language, value));
  if (named !== undefined) {
    return <>{named}</>;
  }
  if (!codeOnly && !looksLikeCode(value)) {
    return <ServiceSentence message={value} />;
  }
  return (
    <>
      {UNKNOWN_CODE}.
      <Tech>
        <code>{value}</code>
      </Tech>
    </>
  );
}
