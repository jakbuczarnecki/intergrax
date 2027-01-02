import { type InterviewState } from "../shared/statements";
import type { Specification } from "../shared/types";
import { useWords } from "../shared/words";
import { type Entry, type FieldShape, type Member } from "./fields";
import { describeScreenTexts } from "../../language/catalog/screens/describe";
import { understandScreenTexts } from "../../language/catalog/screens/understand";
import { useTexts } from "../../language/context";

export type Save = (field: FieldShape, value: unknown, done: string, saved?: () => void) => void;

export interface FieldDraft {
  /** The stored value the editing started from. */
  base: string;
  /** The interview the person saw when they started; saving takes its answers in again. */
  interview: InterviewState | null;
  entries: Entry[];
}

export const draftKey = (specification: Specification, field: FieldShape) => `edit:${specification.scenario_id}:${field.name}`;

/** Says in words what a member of an entry holds. */
export function useShown(): (member: Member, value: unknown) => string {
  const t = useTexts(understandScreenTexts);
  const classes: Readonly<Record<string, string>> = useTexts(describeScreenTexts).describe.classes;
  const { choiceWords, levelWords } = useWords();
  return (member, value) => {
    if (member.type === "flag") {
      return value ? t.yes : t.no;
    }
    if (value === null || value === undefined || value === "") {
      return t.notSet;
    }
    if (member.type !== "choice") {
      return String(value);
    }
    if (member.key === "data_classification") {
      return classes[String(value)] ?? String(value);
    }
    return member.key === "value" ? levelWords(String(value)) : choiceWords(String(value));
  };
}
