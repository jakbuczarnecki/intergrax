// Test helper: the visible text that looks like a code. A <code> element, a technical disclosure and the authority badge
// of a button are technical details that are meant to show.
import openapi from "../../../../../openapi.json";
import { codesIn as codeWordsIn } from "../serverCodes";
import { wordsIn } from "../words";

const { codeText: say, serverCodes } = codeWordsIn("en");
const { contractCodes, words } = wordsIn("en");

/** Every code in capitals that the service may send: read from its contract, so a new code without words fails here. */
function codesIn(node: unknown, found = new Set<string>()): Set<string> {
  if (Array.isArray(node)) {
    node.forEach((item) => codesIn(item, found));
  } else if (typeof node === "object" && node !== null) {
    const { enum: several, const: one } = node as { enum?: unknown; const?: unknown };
    for (const value of [...(Array.isArray(several) ? several : []), one]) {
      if (typeof value === "string" && /^[A-Z][A-Z0-9_]+$/.test(value)) {
        found.add(value);
      }
    }
    Object.values(node).forEach((item) => codesIn(item, found));
  }
  return found;
}

export const SENT = codesIn(openapi);
export const CODES = [...new Set([...SENT, ...contractCodes(), ...serverCodes()])];

export const tokens = (text: string) => text.split(/[^A-Za-z0-9_-]+/);

/** What a person would recognize as a code: capitals or an underscore, and in none of the wordings. */
export const WORDING = new Set(CODES.flatMap((code) => tokens(say(code) === code ? words(code) : say(code))));
export const RAW = new Set(
  CODES.filter((code) => (/^[A-Z0-9_-]{2,}$/.test(code) || code.includes("_")) && !WORDING.has(code)),
);

/** Names the service uses in its own texts for what the screens call the summary, the design and the build request. */
const OLD_NAME = /\b(specification|blueprint|engineering submission)\b/i;

/**
 * What reads like a code whatever list it comes from: lower-case with an underscore, a dotted service name, a stop
 * code, a missing-capability mark or capitals with an underscore. Names of host variables and of secret references (`*_ref`)
 * are data a person types, so they are let through.
 */
const SHAPE = /^(?:(?![a-z0-9_]*_ref$)[a-z]+(?:_[a-z0-9]+)+(?::[a-z0-9_]+)?|sfx\.[a-z_.]+|STOP-[A-Z]+|\[?gap[:[][A-Za-z0-9_:-]*\]?|(?![A-Z0-9_]*_(?:KEY|HOST|URL)$)[A-Z]+(?:_[A-Z0-9]+)+)$/;

const shaped = (text: string) =>
  text
    .split(/[^A-Za-z0-9_.:[\]-]+/)
    .map((token) => token.replace(/[.:]+$/, ""))
    .filter((token) => SHAPE.test(token));

export function shownCodes(): string[] {
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const found: string[] = [];
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (node.parentElement?.closest("code") && !node.parentElement.closest("details, .badge, .muted")) {
      // IDs and fingerprints stand in the open as code; a code of the service only in brackets after its words.
      found.push(...[(node.textContent ?? "").trim()].filter((text) => RAW.has(text) || text.startsWith("sfx.")));
    } else if (!node.parentElement?.closest("code, details, .badge")) {
      // The label of the sandbox is a fixed wording in capitals, not a code.
      const text = (node.textContent ?? "").replaceAll("NOT PRODUCTION", "");
      found.push(
        ...new Set([...tokens(text).filter((token) => RAW.has(token)), ...shaped(text)]),
        ...(OLD_NAME.test(text) ? [text] : []),
      );
    }
  }
  return found;
}

