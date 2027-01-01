// No screen shows a code of the contract to a person: the words of the shared tables stand there instead. Text inside a
// <code> element, a technical disclosure and the authority
// badge of a button is a technical detail that is meant to show.
import { cleanup, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { missionCodes, say } from "./cockpit/words";
import { EFFECT, REUSE } from "./shared/designWords";
import { open, scenarioHost, serve, type Handlers } from "./shared/testing/host";
import { contractCodes, words } from "./shared/words";

const CODES = [...new Set([
  ...contractCodes(), ...missionCodes(), ...Object.keys(REUSE), ...EFFECT.map(([code]) => code)])];

const tokens = (text: string) => text.split(/[^A-Za-z0-9_-]+/);

/** What a person would recognize as a code: capitals or an underscore, and in none of the wordings. */
const WORDING = new Set(CODES.flatMap((code) => tokens(say(code) === code ? words(code) : say(code))));
const RAW = new Set(
  CODES.filter((code) => (/^[A-Z0-9_-]{2,}$/.test(code) || code.includes("_")) && !WORDING.has(code)),
);

function shownCodes(): string[] {
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const found: string[] = [];
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (!node.parentElement?.closest("code, details, .badge")) {
      found.push(...tokens(node.textContent ?? "").filter((token) => RAW.has(token)));
    }
  }
  return found;
}

const lifecycle: Handlers = {
  lifecycle_read: () => ({
    events: [
      {
        sequence: 1,
        from: "DRAFT",
        to: "SPECIFIED",
        event_kind: "TRANSITION",
        intervention_class: "DESIGNED_ANSWER",
        actor: { actor_kind: "HUMAN", principal_id: "anna" },
        door: "STUDIO",
        created_at: "2026-12-01T10:00:00.000000Z",
        evidence_refs: [],
      },
    ],
    specification_validations: [],
  }),
  list_approvals: () => ({ approvals: [], next_after_binding_id: null }),
  resume_session: () => ({
    current_stage: "UNDERSTAND",
    created_at: "2026-12-01T10:00:00.000000Z",
    created_by: { actor_kind: "HUMAN", principal_id: "anna" },
    door: "STUDIO",
    pending_question_ids: [],
    resume_cursor: null,
    active_artifact_refs: [],
  }),
};

const held = [
  "problem-statement", "discovery", "specification", "capability-resolution", "blueprint", "integration-plan"];

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("the main screens", () => {
  it("know the codes they look for", () => {
    for (const code of ["SPECIFIED", "ANSWERED", "FIXTURE_ADAPTER", "STUDIO", "STOP-OK", "PASS"]) {
      expect(RAW.has(code)).toBe(true);
    }
  });

  it.each([
    ["/", /No title yet/],
    ["/help", /What the status of a step means/],
    ["/scenarios/inv", /from Scenario Studio/],
    ["/scenarios/inv/describe", /The problem as recorded/],
    ["/scenarios/inv/discover", /Assumed by the system/],
    ["/scenarios/inv/build", /No build job yet/],
    ["/scenarios/inv/dossier", /No qualification record/],
    ["/scenarios/inv/understand", /Unknown supplier is rejected/],
    ["/scenarios/inv/design", /Unknown supplier is rejected/],
    ["/scenarios/inv/configure", /Mailbox/],
    ["/scenarios/inv/improve", /Summary and design versions/],
    ["/scenarios/inv/timeline", /Summary recorded/],
  ])("%s shows no raw code", async (path, loaded) => {
    serve(scenarioHost(path.endsWith("timeline") ? [...held, "lifecycle"] : held, lifecycle));
    open(path);

    await screen.findAllByText(loaded);
    await waitFor(() => expect(screen.queryByText(/^Loading/)).toBeNull());
    expect(shownCodes()).toEqual([]);
  });
});
