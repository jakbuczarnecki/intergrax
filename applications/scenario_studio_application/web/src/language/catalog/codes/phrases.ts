// The English source of how a sentence of the service is said with its codes in words, and the mark it writes in front
// of an open question. Only the source language rewrites a sentence; another language shows it as sent.

export const PHRASES: ReadonlyArray<[RegExp, string]> = [
  [/gap\[[a-z_]+\]: /g, ""],
  [/\bDETERMINISTIC_SCAFFOLD: /g, "A generated scaffold: "],
  [/\bSCAFFOLD_NOT_A_POC: /g, "A scaffold, not a proof of concept: "],
  [/\bpassing SANDBOX_CERTIFIED record\b/g, "passing record of certification in the sandbox"],
  [/\bSANDBOX_CERTIFIED\b/g, "certified in the sandbox"],
  [/\bPASS or FAIL\b/g, "passed or failed"],
  [/\ba PASS\b/g, "a passing result"],
  [/\bPASS\b/g, "passing"],
];

/** A code in capitals inside a sentence, such as `SANDBOX_TESTED`, `APPROVED` or `HO-2`. */
export const IN_CAPITALS = /\b[A-Z][A-Z0-9]*(?:[_-][A-Z0-9]+)*\b/g;

/** The old names of the artifacts, which a dossier reason still carries, as the screens say them. */
export const NAMES: ReadonlyArray<[RegExp, string]> = [
  [/\bblueprint\b/g, "design"],
  [/\bspecification\b/g, "summary"],
];

/** The mark of an open question, as the service writes it. */
export const OPEN_QUESTION = "Open question: ";
