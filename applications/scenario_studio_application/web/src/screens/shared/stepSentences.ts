// A sentence of `read_steps` in the chosen language. English keeps the wording of `serverText`.
import { stepSentenceTexts } from "../../language/catalog/stepSentences";
import { useLanguage } from "../../language/context";
import type { Language } from "../../language/language";
import { codesIn } from "./serverCodes";

const KEY_BY_SENTENCE = new Map(
  (Object.entries(stepSentenceTexts.en) as [keyof typeof stepSentenceTexts.en, string][]).map(([key, text]) => [
    text,
    key,
  ]),
);

export const stepSentenceKey = (sentence: string) => KEY_BY_SENTENCE.get(sentence);

/** Where only a string fits: the name of a button. */
export function stepSentence(language: Language, sentence: string): string {
  const key = language === "en" ? undefined : stepSentenceKey(sentence);
  return key ? stepSentenceTexts[language][key] : codesIn(language).serverText(sentence);
}

export function useStepSentence(): (sentence: string) => string {
  const { language } = useLanguage();
  return (sentence) => stepSentence(language, sentence);
}
