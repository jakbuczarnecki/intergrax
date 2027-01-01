import { describe, expect, it } from "vitest";
import { EFFECT, REUSE } from "./designWords";
import { ENTRY_ID, PART, PART_NAMES, partName } from "./summaryParts";
import { CHECK_IDS, checkStatusWords, choiceWords, levelWords, provenanceWords, stateWords, who, words } from "./words";

describe("the words of the screens", () => {
  it("name a state, a source, a level and a check the same way in every list", () => {
    expect(words("SPECIFIED")).toBe("Summary recorded");
    expect(stateWords("SPECIFIED")).toBe(words("SPECIFIED"));
    expect(provenanceWords("INFERRED")).toBe(words("INFERRED"));
    expect(levelWords("L1")).toBe(words("L1"));
    for (const id of CHECK_IDS) {
      expect(words(id)).not.toBe(id);
    }
  });

  it("name an actor the same way in a list, in a sentence and behind an ID", () => {
    expect(words("AGENT")).toBe("Software agent");
    expect(choiceWords("AGENT")).toBe("a software agent");
    expect(who({ principal_id: "bot-1", actor_kind: "AGENT" })).toBe("bot-1 (software agent)");
  });

  it("say of a blocked check that it could not be made", () => {
    expect(checkStatusWords("BLOCKED")).toBe("Could not be checked");
    expect(checkStatusWords("PASS")).toBe(words("PASS"));
  });

  it("show a code without words as it is stored", () => {
    expect(partName("constructor")).toBe("constructor");
    expect(partName("later_member")).toBe("later_member");
  });

  it("name every list of statements and never call an extension ready", () => {
    expect(Object.keys(ENTRY_ID).every((list) => list in PART)).toBe(true);
    expect(new Set(PART_NAMES.map(partName)).size).toBe(PART_NAMES.length);
    expect(REUSE["EXTEND"]).toBe("to be extended with new code");
    expect(EFFECT.at(-1)?.[0]).toBe("WRITE");
  });
});
