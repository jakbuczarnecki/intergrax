// Input written on an older version, put onto the newer one on the person's decision (UX 6.10).
import { Banner } from "../../components/Banner";

type Part = unknown;

/** One part of the input whose fate the person has to know. */
export interface Carried {
  /** The part and entry it speaks of; the name may be worded otherwise later. */
  at: string;
  name: string;
  /**
   * BOTH: the newer version changed it too, the input stands. RENAMED: the newer version words it otherwise, the input
   * stands. GONE: the newer version does not hold it any more.
   */
  kind: "BOTH" | "RENAMED" | "GONE";
  /** BOTH: what the newer version holds. RENAMED: the earlier name. GONE: the input. */
  text: string;
}

/** What the parts are called, and the entries of a part that is a record. */
export type Names = Record<string, string | Record<string, string>>;

const nameIn = (names: Names, part: string, entry?: string): string | undefined => {
  const name = names[part];
  return typeof name === "string" ? name : entry === undefined ? undefined : name?.[entry];
};

const isRecord = (value: Part): value is Record<string, Part> =>
  typeof value === "object" && value !== null && !Array.isArray(value);
/** The order in which the fields of a record were written says nothing. */
const inOrder = (_key: string, value: Part) =>
  isRecord(value) ? Object.fromEntries(Object.entries(value).sort(([left], [right]) => (left < right ? -1 : 1))) : value;
const same = (left: Part, right: Part) => JSON.stringify(left, inOrder) === JSON.stringify(right, inOrder);
/** Says in words what a part holds, for the value the person does not see in the form. */
export type Tell = (part: string, value: unknown) => string;

const plain: Tell = (_part, value) => (typeof value === "string" ? value.trim() || "nothing" : "");

/**
 * What the person changed since `before` stays, everything else takes the value of `now`. A record is taken entry by
 * entry and each entry as a whole, so no entry mixes two authors. An entry without a name in the newer version is not
 * there any more. `earlier` is what an earlier change of version already told about this input: it still holds as long
 * as the input stands, and input that was left out stays readable.
 */
export function carryOver<T extends object>(
  before: { input: T; names: Names },
  mine: T,
  now: { input: T; names: Names },
  { tell = plain, earlier = [] }: { tell?: Tell | undefined; earlier?: Carried[] | undefined } = {},
): { value: T; carried: Carried[] } {
  const carried = earlier.filter((item) => item.kind === "GONE");
  const told = (at: string, kind: Carried["kind"]) => earlier.find((item) => item.at === at && item.kind === kind);
  const pick = (was: Part, own: Part, newer: Part, part: string, entry?: string): Part => {
    const at = entry === undefined ? part : `${part}/${entry}`;
    const name = nameIn(now.names, part, entry);
    const started = nameIn(before.names, part, entry);
    const first = told(at, "RENAMED")?.text ?? started;
    if (same(own, was)) {
      return newer;
    }
    if (name === undefined) {
      carried.push({ at, name: started ?? entry ?? part, kind: "GONE", text: tell(part, own) });
      return newer;
    }
    if (first !== undefined && first !== name) {
      carried.push({ at, name, kind: "RENAMED", text: first });
    }
    if (!same(newer, own) && (!same(newer, was) || told(at, "BOTH"))) {
      carried.push({ at, name, kind: "BOTH", text: tell(part, newer) });
    }
    return own;
  };
  const value: Record<string, Part> = {};
  for (const part of Object.keys(now.input) as (keyof T & string)[]) {
    const [was, own, newer]: Part[] = [before.input[part], mine[part], now.input[part]];
    if (isRecord(was) && isRecord(own) && isRecord(newer)) {
      const merged: Record<string, Part> = {};
      for (const entry of new Set([...Object.keys(newer), ...Object.keys(own)])) {
        const kept = pick(was[entry], own[entry], newer[entry], part, entry);
        if (kept !== undefined) {
          merged[entry] = kept;
        }
      }
      value[part] = merged;
    } else {
      value[part] = pick(was, own, newer, part);
    }
  }
  return { value: value as T, carried };
}

const KINDS = [
  ["BOTH", "The newer version changed these too. Your input is used instead; check that this is intended:", "the newer version says"],
  ["RENAMED", "The newer version words these otherwise. Your input is kept; check that it still fits:", "it was"],
  ["GONE", "A newer version did not hold these any more. Your input for them is left out:", "you had"],
] as const;

/** Stays on the screen with the input, until it is saved or discarded. */
export function CarriedOver({ carried }: { carried: Carried[] | undefined }) {
  if (!carried) {
    return null;
  }
  return (
    <Banner tone={carried.length > 0 ? "warning" : "info"}>
      <p>Your input now stands on the newer version. What you did not change shows the newer version.</p>
      {KINDS.map(([kind, explanation, textIs]) => {
        const items = carried.filter((item) => item.kind === kind);
        return items.length > 0 ? (
          <div key={kind}>
            <p>{explanation}</p>
            <ul>
              {items.map((item, index) => (
                <li key={index} className="user-text">
                  {item.name}
                  {item.text ? ` (${textIs}: ${item.text})` : ""}
                </li>
              ))}
            </ul>
          </div>
        ) : null;
      })}
    </Banner>
  );
}
