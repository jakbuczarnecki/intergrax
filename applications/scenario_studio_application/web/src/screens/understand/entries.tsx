import { type InterviewState } from "../shared/statements";
import type { Specification } from "../shared/types";
import { choiceWords, levelWords } from "../shared/words";
import { type Entry, type FieldShape, type Member } from "./fields";

export type Save = (field: FieldShape, value: unknown, done: string, saved?: () => void) => void;

export interface FieldDraft {
  /** The stored value the editing started from. */
  base: string;
  /** The interview the person saw when they started; saving takes its answers in again. */
  interview: InterviewState | null;
  entries: Entry[];
}

export const draftKey = (specification: Specification, field: FieldShape) => `edit:${specification.scenario_id}:${field.name}`;

export function shown(member: Member, value: unknown): string {
  if (member.type === "flag") {
    return value ? "yes" : "no";
  }
  if (value === null || value === undefined || value === "") {
    return "not set";
  }
  if (member.type !== "choice") {
    return String(value);
  }
  return member.key === "value" ? levelWords(String(value)) : choiceWords(String(value));
}
