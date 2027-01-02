// The Polish walk of the screen: its main path and one state of error.
import { fireEvent, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { installDom } from "../testHarness";
import { discovery, open, ref, Refusal, scenarioHost, serve } from "../shared/testing/host";

installDom();

beforeEach(() => {
  vi.spyOn(navigator, "languages", "get").mockReturnValue(["pl-PL"]);
});

const fill = async (label: string, value: string) =>
  fireEvent.change(await screen.findByLabelText(label), { target: { value } });
const press = async (name: string | RegExp) => fireEvent.click(await screen.findByRole("button", { name }));

const interview = () => ({
  scenario_id: "inv",
  discovery_ref: ref("discovery", 2, "b"),
  completeness_bp: 6250,
  next_question_id: "q.actors",
  next_question_text: "Who takes part?",
  open_questions: [],
  open_assumptions: discovery.inferred_facts,
  model_assistance: { configured: false, provider: null, model: null },
});

describe("Interview in Polish", () => {
  it("asks, and says in Polish that an answer was not stored", async () => {
    serve(
      scenarioHost(["problem-statement", "discovery"], {
        read_interview: interview,
        discovery_turn: () => new Refusal(500, "sfx.test.refused", "not now"),
      }),
    );
    open("/scenarios/inv/discover");
    expect(await screen.findByText(/Kompletność według usługi: 62,5%\./)).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Przyjęte przez system, niepotwierdzone" })).toBeTruthy();
    await fill("Odpowiedź", "Accountant");
    await press(/^Zapisz odpowiedź/);
    expect(await screen.findByText("sfx.test.refused")).toBeTruthy();
  });

  it("sends a person to the description first", async () => {
    serve(scenarioHost([], { list_scenarios: () => ({ workspace_id: "ws-1", scenarios: [], next_after_scenario_id: null }) }));
    open("/scenarios/inv/discover");
    expect(await screen.findByRole("link", { name: "Najpierw opisz scenariusz." })).toBeTruthy();
  });
});
