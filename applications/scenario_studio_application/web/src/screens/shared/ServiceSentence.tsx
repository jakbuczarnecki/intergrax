// A sentence the service wrote. In the source language it reads as before. In another language the words come from
// the code of the message, and the sentence itself stays beside them, marked as the text of the service.
// Never for what a person wrote.
import type { ReactNode } from "react";
import { sharedTexts } from "../../language/catalog/shared";
import { stepSentenceTexts } from "../../language/catalog/stepSentences";
import { useLanguage, useTexts } from "../../language/context";
import { SOURCE_LANGUAGE } from "../../language/language";
import { codesIn } from "./serverCodes";
import { refusalWords } from "./serviceWords";
import { stepSentenceKey } from "./stepSentences";

interface Props {
  message: string;
  /** The code that came with the message; without one, the code in front of the message is read. */
  code?: string | undefined;
  /** What the source language shows instead of the sentence as `serverText` says it. */
  source?: ReactNode;
}

/** The text of the service as it was sent, in its own language. */
export function ServiceText({ message }: { message: string }) {
  const t = useTexts(sharedTexts);
  return (
    <span className="muted user-text">
      ({t.serviceText}: <span lang={SOURCE_LANGUAGE}>{message}</span>)
    </span>
  );
}

export function ServiceSentence({ message, code, source }: Props) {
  const { language } = useLanguage();
  const t = useTexts(sharedTexts);
  const { codeWords, serverText } = codesIn(language);
  if (language === SOURCE_LANGUAGE) {
    return <>{source ?? serverText(message)}</>;
  }
  const key = stepSentenceKey(message);
  if (key) {
    return <>{stepSentenceTexts[language][key]}</>;
  }
  const wordsOf = (value: string) => codeWords(value) ?? refusalWords(language, value);
  const alone = wordsOf(message);
  if (alone !== undefined) {
    return <>{alone}</>;
  }
  const carried = code ?? /^(sfx(?:\.[a-z0-9_]+)+): /.exec(message)?.[1];
  return (
    <>
      {(carried && wordsOf(carried)) || t.serviceNoWords} <ServiceText message={message} />
    </>
  );
}
