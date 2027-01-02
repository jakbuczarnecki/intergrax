import { cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  discovery,
  digest,
  open,
  plan,
  ref,
  Refusal,
  scenarioHost,
  serve,
  statements,
  specification,
  summary,
  type Handlers,
} from "./shared/testing/host";
import { wordsIn } from "./shared/words";

const { kindWords } = wordsIn("en");

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const click = (name: string | RegExp) => fireEvent.click(screen.getByRole("button", { name }));

/** A host on which, once `saved.newer` is set, somebody else has stored version 2 of one record. */
function hostWithNewer(kind: string, saved: { newer: boolean }, content: Record<string, unknown> = {}): Handlers {
  const base = scenarioHost(undefined, { store_integration_plan: () => ({ ...plan, version: 3 }) });
  const isNewer = (body: Record<string, unknown>) => saved.newer && String(body["artifact_id"]).endsWith(`:${kind}`);
  const version = kind === "discovery" ? 3 : 2;
  const facts = [...discovery.inferred_facts, { fact_id: "group:actors", statement: "Auditor", source: "ANSWERED", confidence_bp: null }];
  const newer = { version, canonical_digest: digest("7"), ...(kind === "discovery" ? { inferred_facts: facts } : {}), ...content };
  return {
    ...base,
    list_artifacts: (body) => {
      const answer = base["list_artifacts"]?.(body) as { artifacts: { kind: string }[] };
      const artifacts = answer.artifacts.map((item) =>
        saved.newer && item.kind === kind ? { ...item, latest_version: version } : item,
      );
      return { ...answer, artifacts };
    },
    list_versions: (body) =>
      isNewer(body)
        ? { versions: [{ artifact_ref: ref(kind, version, "7") }], next_after_version: null }
        : base["list_versions"]?.(body),
    read_version: (body) => {
      const record = base["read_version"]?.(body) as Record<string, unknown>;
      return isNewer(body) && (kind !== "discovery" || body["version"] === version) ? { ...record, ...newer } : record;
    },
  };
}

/** Leaves the scenario and opens the same step again, without signing out. */
async function comeBackTo(step: string) {
  fireEvent.click(screen.getByRole("link", { name: "Scenarios" }));
  fireEvent.click(await screen.findByRole("link", { name: /^Resume/ }));
  fireEvent.click(await screen.findByRole("link", { name: `Open ${step}` }));
}

/** No warning about unsaved input when the page is closed. */
const leavingIsSafe = () => window.dispatchEvent(new Event("beforeunload", { cancelable: true }));

describe("SCR-01 scenario home", () => {
  it("lists the server's scenarios in business words", async () => {
    serve(scenarioHost());
    open("/");

    expect(await screen.findByRole("cell", { name: "Summary recorded" })).toBeTruthy();
    expect(screen.getByRole("link", { name: "Resume inv" }).getAttribute("href")).toBe("/scenarios/inv");
  });

  it("says that the workspace is empty", async () => {
    serve({ list_scenarios: () => ({ workspace_id: "ws-1", scenarios: [], next_after_scenario_id: null }) });
    open("/");

    expect(await screen.findByText(/no scenario yet/)).toBeTruthy();
  });

  it("shows loading, then a refusal that is not permitted", async () => {
    serve({ list_scenarios: () => new Refusal(403, "sfx.policy.not_permitted", "You may not list.") });
    open("/");

    expect(screen.getByText("Loading the scenarios…")).toBeTruthy();
    expect(await screen.findByText("You may not list.")).toBeTruthy();
    expect(screen.getByText(/Your account may not do this/)).toBeTruthy();
  });
});

describe("SCR-02 describe", () => {
  it("shows the recorded text as text and the server's state", async () => {
    serve(scenarioHost());
    open("/scenarios/inv/describe");

    expect(await screen.findByText("Invoices arrive <img src=x> by mail.")).toBeTruthy();
    expect(document.querySelector("img")).toBeNull();
    expect(screen.getByText("State: Summary recorded")).toBeTruthy();
  });

  it("says after the move to the new scenario that it was opened", async () => {
    serve(scenarioHost(["problem-statement"], { open_scenario: () => ({}) }));
    open("/new");
    for (const [label, value] of [
      ["Scenario ID", "inv"],
      ["The business problem", "Sort invoices"],
      ["What should be achieved", "Sorted"],
      ["Business area", "finance"],
      ["Work item ID", "wi-1"],
    ] as const) {
      fireEvent.change(screen.getByLabelText(label), { target: { value } });
    }
    click("Open the scenario");

    expect(await screen.findByText("The problem as recorded")).toBeTruthy();
    expect(screen.getAllByText("The scenario was opened.")).toHaveLength(1);
  });

  it("keeps unsent input while the user moves away, and reports a refusal", async () => {
    serve({
      list_scenarios: () => ({ workspace_id: "ws-1", scenarios: [], next_after_scenario_id: null }),
      open_scenario: () => new Refusal(422, "sfx.policy.secret_value", "The statement holds a secret."),
    });
    open("/new");
    const fill = (label: string, value: string) =>
      fireEvent.change(screen.getByLabelText(label), { target: { value } });
    fill("Scenario ID", "inv");
    fill("The business problem", "Sort invoices");
    fireEvent.click(screen.getByRole("link", { name: "Scenarios" }));
    fireEvent.click(await screen.findByRole("link", { name: "New scenario" }));

    expect((screen.getByLabelText("The business problem") as HTMLTextAreaElement).value).toBe("Sort invoices");

    fill("What should be achieved", "Sorted");
    fill("Business area", "finance");
    fill("Work item ID", "wi-1");
    click("Open the scenario");

    expect(await screen.findByText("The statement holds a secret.")).toBeTruthy();
  });

  it("shows the quarantine state the server reports for an upload", async () => {
    serve(
      scenarioHost(undefined, {
        intake_sources: () => ({
          sources: [{ source_id: "a.txt", origin: "a.txt", validation_status: "QUARANTINED" }],
        }),
      }),
    );
    open("/scenarios/inv/describe");
    const file = new File(["invented"], "a.txt", { type: "text/plain" });
    // jsdom has no File.arrayBuffer; browsers do.
    Object.assign(file, { arrayBuffer: async () => new TextEncoder().encode("invented").buffer });
    fireEvent.change(await screen.findByLabelText("Document file"), { target: { files: [file] } });
    fireEvent.change(screen.getByLabelText("Upload batch ID"), { target: { value: "batch-1" } });

    expect(screen.getByText(/Confirm that the document is invented/)).toBeTruthy();

    fireEvent.click(screen.getByRole("checkbox"));
    click("Upload");

    expect(await screen.findByText("Held in quarantine, not used")).toBeTruthy();
  });
});

describe("SCR-03 interview", () => {
  const draftState = { list_scenarios: () => ({ scenarios: [{ ...summary, state: "DRAFT" }], next_after_scenario_id: null }) };

  const turn = (next: string | null) => ({
    discovery: { ...discovery, version: next ? 3 : 4 },
    next_question_id: next,
    next_question_text: next ? "Who takes part?" : null,
  });

  it("starts, stores one answer and shows one success message", async () => {
    const calls = serve(
      scenarioHost(["problem-statement"], {
        ...draftState,
        discovery_turn: (body) => turn(body["action"] === "START" ? "q.actors" : null),
      }),
    );
    open("/scenarios/inv/discover");
    fireEvent.click(await screen.findByRole("button", { name: "Start the interview" }));
    fireEvent.change(await screen.findByLabelText("Your answer"), { target: { value: "Accountant" } });
    click("Store answer");

    expect(await screen.findByText("The answer was stored.")).toBeTruthy();
    expect(screen.queryByText("The interview started.")).toBeNull();
    expect(calls.filter((call) => call.operation === "discovery_turn").at(-1)?.body["answer"]).toBe("Accountant");
    expect(document.body.textContent).not.toContain("{\"");
  });

  const interview = (assumptions: unknown[]) => ({
    scenario_id: "inv",
    discovery_ref: ref("discovery", 2, "b"),
    completeness_bp: 6250,
    next_question_id: "q.actors",
    next_question_text: "Who takes part?",
    open_questions: [],
    open_assumptions: assumptions,
    model_assistance: { configured: false, provider: null, model: null },
  });

  it("names the language model of the interview, and says so when there is none", async () => {
    serve(scenarioHost(["problem-statement", "discovery"], { ...draftState, read_interview: () => interview([]) }));
    open("/scenarios/inv/discover");
    expect(await screen.findByText(/^No language model is set up for this Studio/)).toBeTruthy();
    cleanup();

    const model_assistance = { configured: true, provider: "ollama", model: "llama3.1:8b" };
    serve(
      scenarioHost(["problem-statement", "discovery"], {
        ...draftState,
        read_interview: () => ({ ...interview([]), model_assistance }),
      }),
    );
    open("/scenarios/inv/discover");
    expect(await screen.findByText(/^The language model llama3\.1:8b \(ollama\) reads your answers/)).toBeTruthy();
    expect(screen.queryByText(/model configuration version/)).toBeNull();
    cleanup();

    const configured = { ...model_assistance, configuration_version: 2 };
    serve(
      scenarioHost(["problem-statement", "discovery"], {
        ...draftState,
        read_interview: () => ({ ...interview([]), model_assistance: configured }),
      }),
    );
    open("/scenarios/inv/discover");
    expect(await screen.findByText(/It was chosen in model configuration version 2\.$/)).toBeTruthy();
  });

  it.each([
    ["INVALID_REPLY", "gave a reply that could not be used"],
    ["FAILED", "did not answer"],
  ])("says that the answer was stored and the model gave nothing: %s", async (outcome, text) => {
    const answered = {
      turn_index: 1,
      question_id: "q.actors",
      question_text: "Who takes part?",
      answer_text_untrusted: "Accountant",
      answer_kind: "ANSWERED",
      model_use: { provider: "ollama", model: "llama3.1:8b", outcome },
    };
    serve(
      scenarioHost(["problem-statement", "discovery"], {
        ...draftState,
        read_interview: () => interview([]),
        discovery_turn: () => ({ ...turn(null), discovery: { ...discovery, version: 3, turns: [answered] } }),
      }),
    );
    open("/scenarios/inv/discover");
    fireEvent.change(await screen.findByLabelText("Your answer"), { target: { value: "Accountant" } });
    click("Store answer");
    const note = `The answer was stored. The language model llama3.1:8b ${text}, so it proposed no assumption.`;
    expect(await screen.findByText(note)).toBeTruthy();
  });

  it("shows the stored open question after a reload, and no empty control for assumptions", async () => {
    serve(scenarioHost(["problem-statement", "discovery"], { ...draftState, read_interview: () => interview([]) }));
    open("/scenarios/inv/discover");

    expect(await screen.findByRole("heading", { name: "Who takes part?" })).toBeTruthy();
    expect(screen.queryByRole("region", { name: "Assumptions" })).toBeNull();
  });

  it("answers the stored open question after a new sign-in, and sends nothing for blank text", async () => {
    const calls = serve(
      scenarioHost(["problem-statement", "discovery"], {
        ...draftState,
        read_interview: () => interview([]),
        discovery_turn: () => turn(null),
      }),
    );
    open("/scenarios/inv/discover");
    const answer = await screen.findByLabelText("Your answer");
    fireEvent.change(answer, { target: { value: "   " } });
    fireEvent.submit(answer.closest("form") as HTMLFormElement);
    expect(calls.some((call) => call.operation === "discovery_turn")).toBe(false);

    fireEvent.change(answer, { target: { value: "Accountant" } });
    click("Store answer");

    expect(await screen.findByText("The answer was stored.")).toBeTruthy();
    expect(calls.find((call) => call.operation === "discovery_turn")?.body).toMatchObject({
      action: "ANSWER",
      question_id: "q.actors",
      question_text: "Who takes part?",
      answer: "Accountant",
    });
  });

  it("keeps what the person wrote on while the answer was being stored", async () => {
    let finish = () => {};
    const stored = new Promise<void>((resolve) => (finish = resolve));
    serve(
      scenarioHost(["problem-statement", "discovery"], {
        ...draftState,
        read_interview: () => interview([]),
        discovery_turn: () => stored.then(() => turn(null)),
      }),
    );
    open("/scenarios/inv/discover");
    fireEvent.change(await screen.findByLabelText("Your answer"), { target: { value: "Accountant" } });
    click("Store answer");
    fireEvent.change(screen.getByLabelText("Your answer"), { target: { value: "Accountant and auditor" } });
    finish();

    expect(await screen.findByText("The answer was stored.")).toBeTruthy();
    const left = within(await screen.findByRole("region", { name: "Answer that was not stored" }));
    expect(left.getByText("Accountant and auditor")).toBeTruthy();
  });

  it("does not count blank text as input that could be lost", async () => {
    serve(scenarioHost(["problem-statement", "discovery"], { ...draftState, read_interview: () => interview([]) }));
    open("/scenarios/inv/discover");
    const answer = (await screen.findByLabelText("Your answer")) as HTMLTextAreaElement;
    fireEvent.change(answer, { target: { value: "  " } });
    expect(answer.value).toBe("  ");
    expect(leavingIsSafe()).toBe(true);
    fireEvent.change(answer, { target: { value: "  A" } });
    expect(leavingIsSafe()).toBe(false);
    fireEvent.change(answer, { target: { value: "" } });
    expect(leavingIsSafe()).toBe(true);
  });

  it("does not prefill an answer under the same question in other words", async () => {
    let asked = { next_question_id: "q.truth/G-001", next_question_text: "How is goal one measured?" };
    serve(
      scenarioHost(["problem-statement", "discovery"], {
        ...draftState,
        read_interview: () => ({ ...interview([]), ...asked }),
      }),
    );
    open("/scenarios/inv/discover");
    fireEvent.change(await screen.findByLabelText("Your answer"), { target: { value: "By hand" } });
    asked = { ...asked, next_question_text: "How is the new goal measured?" };
    await comeBackTo("Discover");

    expect(await screen.findByRole("heading", { name: "How is the new goal measured?" })).toBeTruthy();
    expect((screen.getByLabelText("Your answer") as HTMLTextAreaElement).value).toBe("");
    const left = within(screen.getByRole("region", { name: "Answer that was not stored" }));
    expect(left.getByText("By hand")).toBeTruthy();
    expect(left.getByText("How is goal one measured?")).toBeTruthy();
  });

  it("shows the question open now after a refused answer, and keeps the text", async () => {
    let asked = { next_question_id: "q.actors", next_question_text: "Who takes part?" };
    const calls = serve(
      scenarioHost(["problem-statement", "discovery"], {
        ...draftState,
        read_interview: () => ({ ...interview([]), ...asked }),
        discovery_turn: () => {
          if (asked.next_question_id === "q.actors") {
            asked = { next_question_id: "q.volume", next_question_text: "How many cases per day?" };
            return new Refusal(409, "sfx.discovery.stale_question", "the answer is not for the open question");
          }
          return turn(null);
        },
      }),
    );
    open("/scenarios/inv/discover");
    fireEvent.change(await screen.findByLabelText("Your answer"), { target: { value: "Accountant" } });
    click("Store answer");

    expect(await screen.findByRole("heading", { name: "How many cases per day?" })).toBeTruthy();
    expect(screen.getByText("Accountant")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Your answer"), { target: { value: "20" } });
    click("Store answer");

    expect(await screen.findByText("The answer was stored.")).toBeTruthy();
    expect(calls.filter((call) => call.operation === "discovery_turn").at(-1)?.body).toMatchObject({
      question_id: "q.volume",
      answer: "20",
    });
    expect(screen.getByText("Accountant")).toBeTruthy();
  });

  it("keeps what was written when the question is skipped", async () => {
    const calls = serve(
      scenarioHost(["problem-statement", "discovery"], {
        ...draftState,
        read_interview: () => interview([]),
        discovery_turn: () => ({
          ...turn("q.volume"),
          next_question_text: "How many cases per day?",
        }),
      }),
    );
    open("/scenarios/inv/discover");
    fireEvent.change(await screen.findByLabelText("Your answer"), { target: { value: "Accountant" } });
    click("Skip this question");

    expect(await screen.findByText(/What you wrote was not stored; it is kept here/)).toBeTruthy();
    expect(calls.find((call) => call.operation === "discovery_turn")?.body).toMatchObject({ answer: null });
    const left = within(screen.getByRole("region", { name: "Answer that was not stored" }));
    expect(left.getByText("Accountant")).toBeTruthy();
  });

  it("never shows text written for one question under another one", async () => {
    let asked = { next_question_id: "q.actors", next_question_text: "Who takes part?" };
    const calls = serve(
      scenarioHost(["problem-statement", "discovery"], {
        ...draftState,
        read_interview: () => ({ ...interview([]), ...asked }),
      }),
    );
    open("/scenarios/inv/discover");
    fireEvent.change(await screen.findByLabelText("Your answer"), { target: { value: "Accountant" } });
    expect(screen.getByText("Not stored yet.")).toBeTruthy();

    asked = { next_question_id: "q.volume", next_question_text: "How many cases per day?" };
    fireEvent.click(screen.getByRole("link", { name: "Scenarios" }));
    fireEvent.click(await screen.findByRole("link", { name: /^Resume/ }));
    fireEvent.click(await screen.findByRole("link", { name: "Open Discover" }));

    expect(await screen.findByRole("heading", { name: "How many cases per day?" })).toBeTruthy();
    expect((screen.getByLabelText("Your answer") as HTMLTextAreaElement).value).toBe("");
    const left = within(screen.getByRole("region", { name: "Answer that was not stored" }));
    expect(left.getByText("Accountant")).toBeTruthy();
    expect(left.getByText("Who takes part?")).toBeTruthy();
    expect(calls.some((call) => call.operation === "discovery_turn")).toBe(false);

    click("Discard this text");
    expect(screen.queryByText("Accountant")).toBeNull();
    expect(leavingIsSafe()).toBe(true);
  });

  it("confirms or corrects one assumption", async () => {
    const calls = serve(
      scenarioHost(["problem-statement", "discovery"], {
        ...draftState,
        read_interview: () => interview(discovery.inferred_facts),
        confirm_assumption: () => ({}),
        edit_discovery: () => ({}),
      }),
    );
    open("/scenarios/inv/discover");
    fireEvent.click(await screen.findByRole("button", { name: /This is right/ }));

    expect(await screen.findByText("The assumption was confirmed.")).toBeTruthy();
    expect(calls.find((call) => call.operation === "confirm_assumption")?.body["fact_id"]).toBe("assume:1-1");

    fireEvent.change(screen.getByLabelText("Or write what is right"), { target: { value: "VAT is 8 percent" } });
    click("Save the correction");

    expect(await screen.findByText("The assumption was corrected.")).toBeTruthy();
    expect(calls.find((call) => call.operation === "edit_discovery")?.body["set_facts"]).toEqual({
      "assume:1-1": "VAT is 8 percent",
    });
  });

  it("keeps a correction that was written on while it was stored, and one that was passed over", async () => {
    let finish = () => {};
    const stored = new Promise<void>((resolve) => (finish = resolve));
    let assumptions = discovery.inferred_facts;
    const calls = serve(
      scenarioHost(["problem-statement", "discovery"], {
        ...draftState,
        read_interview: () => interview(assumptions),
        confirm_assumption: () => ({}),
        edit_discovery: () => stored,
      }),
    );
    open("/scenarios/inv/discover");
    fireEvent.change(await screen.findByLabelText("Or write what is right"), { target: { value: "VAT is 8" } });
    click(/This is right/);
    expect(await screen.findByText(/What you wrote was not stored; it is kept here/)).toBeTruthy();
    expect((screen.getByLabelText("Or write what is right") as HTMLTextAreaElement).value).toBe("VAT is 8");

    click("Save the correction");
    fireEvent.change(screen.getByLabelText("Or write what is right"), { target: { value: "VAT is 8 percent" } });
    assumptions = [];
    finish();

    const left = within(await screen.findByRole("region", { name: "Correction that was not stored" }));
    expect(left.getByText("VAT is 8 percent")).toBeTruthy();
    expect(left.getByText(/an assumption that is not open now/)).toBeTruthy();
    expect(calls.find((call) => call.operation === "edit_discovery")?.body["set_facts"]).toEqual({
      "assume:1-1": "VAT is 8",
    });
    fireEvent.click(left.getByRole("button", { name: "Discard this text" }));
    expect(screen.queryByText("VAT is 8 percent")).toBeNull();
    expect(leavingIsSafe()).toBe(true);
  });

  it("keeps the assumption when the service refuses", async () => {
    serve(
      scenarioHost(["problem-statement", "discovery"], {
        ...draftState,
        confirm_assumption: () => new Refusal(409, "sfx.discovery.not_an_assumption", "not an open assumption"),
      }),
    );
    open("/scenarios/inv/discover");
    fireEvent.click(await screen.findByRole("button", { name: /This is right/ }));

    expect(await screen.findByText("not an open assumption")).toBeTruthy();
    expect(screen.getByRole("region", { name: "Assumptions" })).toBeTruthy();
  });
});

describe("SCR-04 understand", () => {
  it("lists automatic rules and names what is not confirmed", async () => {
    serve(scenarioHost());
    open("/scenarios/inv/understand");

    const automatic = await screen.findByRole("region", { name: "Automatic decisions" });
    expect(within(automatic).getByText("Unknown supplier is rejected")).toBeTruthy();
    const before = screen.getByRole("region", { name: "Before you continue" });
    expect(within(before).getByText("Assumption: VAT is 23 percent")).toBeTruthy();
    expect(within(before).getByText("Unknown supplier is rejected")).toBeTruthy();
    expect(within(before).getByText(/^What comes in, as a whole \(source not recorded\)/)).toBeTruthy();
    expect(screen.queryByText("You said", { selector: "h2 *" })).toBeTruthy();
    const rules = within(screen.getByRole("region", { name: "Rules" }));
    expect(rules.queryByText("You said")).toBeNull();
    expect(rules.getByText("Not confirmed by a person")).toBeTruthy();
    expect(screen.getByText(digest("c"))).toBeTruthy();
  });

  it("shows the stored answer beside a part that was not filled from it, and nothing where none is stored", async () => {
    const base = scenarioHost();
    const turns = [
      {
        turn_index: 0,
        question_id: "q.non_functional",
        question_text: "How many cases per day?",
        answer_kind: "ANSWERED",
        answer_text_untrusted: "About 200 invoices per day",
        answered_by: null,
      },
    ];
    serve({
      ...base,
      read_version: (body) =>
        String(body["artifact_id"]).endsWith(":discovery") ? { ...discovery, turns } : base["read_version"]?.(body),
    });
    open("/scenarios/inv/understand");

    const volume = within(await screen.findByRole("region", { name: "Volume and speed" }));
    expect(await volume.findByText("About 200 invoices per day")).toBeTruthy();
    const inputs = within(screen.getByRole("region", { name: "What comes in" }));
    expect(inputs.queryByText(/Original answer to/)).toBeNull();
  });

  it("corrects an inferred statement and carries earlier hand edits", async () => {
    const calls = serve(
      scenarioHost(undefined, {
        store_specification: () => ({ ...specification, version: 2, canonical_digest: digest("2") }),
      }),
    );
    open("/scenarios/inv/understand");
    fireEvent.click(await screen.findByRole("button", { name: "This is wrong (Rules 1)" }));
    fireEvent.change(screen.getByLabelText("Rule"), { target: { value: "Unknown supplier goes to a person" } });
    fireEvent.click(screen.getByLabelText("Applied automatically as a fixed rule"));
    click("Save correction");

    expect(await screen.findByText("Rules: the correction was saved as a new version.")).toBeTruthy();
    expect(calls.find((call) => call.operation === "store_specification")?.body["edits"]).toEqual({
      title: "Match invoices",
      business_rules: [{ rule_id: "BR-001", statement: "Unknown supplier goes to a person", deterministic: false }],
    });
  });

  it("closes the form after a save without a change", async () => {
    serve(scenarioHost(undefined, { store_specification: () => specification }));
    open("/scenarios/inv/understand");
    fireEvent.click(await screen.findByRole("button", { name: "This is wrong (Rules 1)" }));
    click("Save correction");

    await screen.findByText("Rules: the correction was saved as a new version.");
    await waitFor(() => expect(screen.queryByRole("form", { name: "Edit Rules" })).toBeNull());
  });

  it("leaves an editor open that was opened after the save was sent", async () => {
    let finish = () => {};
    const stored = new Promise<void>((resolve) => (finish = resolve));
    serve(scenarioHost(undefined, { store_specification: () => stored.then(() => specification) }));
    open("/scenarios/inv/understand");
    fireEvent.click(await screen.findByRole("button", { name: "This is wrong (Rules 1)" }));
    click("Save correction");
    click("Discard changes");
    fireEvent.click(await screen.findByRole("button", { name: "This is wrong (Rules 1)" }));
    finish();

    await screen.findByText("Rules: the correction was saved as a new version.");
    expect(screen.getByRole("form", { name: "Edit Rules" })).toBeTruthy();
  });

  it("does not take an erased technical name for input that could be lost", async () => {
    serve(scenarioHost(["problem-statement", "discovery"]));
    open("/scenarios/inv/understand");
    fireEvent.change(await screen.findByLabelText("Short technical name"), { target: { value: "invoice_check" } });
    expect(leavingIsSafe()).toBe(false);
    fireEvent.change(screen.getByLabelText("Short technical name"), { target: { value: "" } });
    await waitFor(() => expect(leavingIsSafe()).toBe(true));
  });

  it("sends a box left unchecked in a new rule as no", async () => {
    const calls = serve(
      scenarioHost(undefined, {
        store_specification: () => ({ ...specification, version: 2, canonical_digest: digest("2") }),
      }),
    );
    open("/scenarios/inv/understand");
    fireEvent.click(await screen.findByRole("button", { name: "This is wrong (Rules 1)" }));
    click("Add an entry");
    fireEvent.change(screen.getAllByLabelText("Rule")[1] as HTMLElement, { target: { value: "Ask above 5000" } });
    click("Save correction");

    await screen.findByText("Rules: the correction was saved as a new version.");
    const edits = calls.find((call) => call.operation === "store_specification")?.body["edits"];
    expect((edits as { business_rules: unknown[] }).business_rules[1]).toMatchObject({
      statement: "Ask above 5000",
      deterministic: false,
    });
  });

  it("forgets the technical name once the first summary is stored, and sends the interview version", async () => {
    const calls = serve(
      scenarioHost(["problem-statement", "discovery"], { store_specification: () => specification }),
    );
    open("/scenarios/inv/understand");
    fireEvent.change(await screen.findByLabelText("Short technical name"), { target: { value: "invoice_check" } });
    expect(leavingIsSafe()).toBe(false);
    click("Write the summary");

    expect(await screen.findByText("The summary was written.")).toBeTruthy();
    await waitFor(() => expect(leavingIsSafe()).toBe(true));
    expect(calls.find((call) => call.operation === "store_specification")?.body).toMatchObject({
      expected_version: 0,
      discovery_version: 2,
    });
  });

  it("says that the interview went on after the summary was written", async () => {
    serve(hostWithNewer("discovery", { newer: true }));
    open("/scenarios/inv/understand");

    expect(await screen.findByText(/The interview changed after this summary was written/)).toBeTruthy();
  });

  it("does not call an interview newer when only a confirmation was recorded in it", async () => {
    const host = hostWithNewer("discovery", { newer: true });
    const same = (body: Record<string, unknown>) => ({
      ...(host["read_version"]?.(body) as object),
      ...(String(body["artifact_id"]).endsWith(":discovery") ? { inferred_facts: discovery.inferred_facts } : {}),
    });
    serve({ ...host, read_version: same });
    open("/scenarios/inv/understand");

    expect(await screen.findByRole("button", { name: "Confirm rules as correct" })).toBeTruthy();
    expect(screen.queryByText(/The interview changed after this summary was written/)).toBeNull();
  });

  it("asks about answers that came after the editing began, and keeps the input", async () => {
    const saved = { newer: false };
    const calls = serve({ ...hostWithNewer("discovery", saved), store_specification: () => ({ ...specification, version: 2 }) });
    open("/scenarios/inv/understand");
    fireEvent.click(await screen.findByRole("button", { name: "This is wrong (Rules 1)" }));
    fireEvent.change(screen.getByLabelText("Rule"), { target: { value: "Unknown supplier goes to a person" } });
    saved.newer = true;
    await comeBackTo("Understand");

    expect(await screen.findByText(/The interview changed after you started\./)).toBeTruthy();
    fireEvent.submit(screen.getByRole("form", { name: "Edit Rules" }));
    expect(calls.some((call) => call.operation === "store_specification")).toBe(false);

    click("Keep my input and take in the newer answers");
    click("Save correction");
    await waitFor(() =>
      expect(calls.find((call) => call.operation === "store_specification")?.body).toMatchObject({
        discovery_version: 3,
        edits: { business_rules: [{ statement: "Unknown supplier goes to a person" }] },
      }),
    );
  });

  it("shows the summary another person wrote first, and drops the technical name", async () => {
    let written = false;
    const without = scenarioHost(["problem-statement", "discovery"]);
    const full = scenarioHost(undefined);
    serve({
      ...full,
      list_artifacts: (body) => (written ? full : without)["list_artifacts"]?.(body),
      store_specification: () => {
        written = true;
        return new Refusal(409, "sfx.persistence.conflict", "the specification has another version");
      },
    });
    open("/scenarios/inv/understand");
    fireEvent.change(await screen.findByLabelText("Short technical name"), { target: { value: "invoice_check" } });
    expect(leavingIsSafe()).toBe(false);
    click("Write the summary");

    expect(await screen.findByRole("button", { name: "Confirm rules as correct" })).toBeTruthy();
    await waitFor(() => expect(leavingIsSafe()).toBe(true));
  });

  it("previews what is missing before the first summary is stored", async () => {
    const calls = serve(
      scenarioHost(["problem-statement", "discovery"], {
        preview_specification: () => ({
          scenario_id: "inv",
          discovery_record_ref: ref("discovery", 2, "b"),
          document: {},
          issues: [{ pointer: "/outputs", code: "sfx.specification.missing", message: "No output is named." }],
          notices: [{ pointer: "/non_functional", code: "sfx.spec.targets_not_set", message: "the answer was: 200 a day" }],
          pending_question_id: null,
          previous_run: null,
          rule_checks: null,
          statements: null,
        }),
      }),
    );
    open("/scenarios/inv/understand");
    fireEvent.change(await screen.findByLabelText("Short technical name"), { target: { value: "invoice_check" } });
    click("Preview before saving");

    const shown = await screen.findByRole("region", { name: "Preview, nothing is stored" });
    expect(within(shown).getByText(/No output is named/)).toBeTruthy();
    expect(within(shown).getByText(/the answer was: 200 a day/)).toBeTruthy();
    expect(calls.some((call) => call.operation === "store_specification")).toBe(false);
  });

  it("saves nothing when the summary changed elsewhere", async () => {
    const calls = serve(
      scenarioHost(undefined, {
        list_versions: () => ({ versions: [{ artifact_ref: ref("specification", 2, "7") }], next_after_version: null }),
      }),
    );
    open("/scenarios/inv/understand");
    fireEvent.click(await screen.findByRole("button", { name: "Confirm rules as correct" }));

    expect(await screen.findByText(/This attempt saved nothing/)).toBeTruthy();
    expect(calls.some((call) => call.operation === "store_specification")).toBe(false);
  });
});

describe("SCR-04 confirm as it stands", () => {
  const button = { name: "Confirm as it stands (Unknown supplier is rejected)" };
  const sources = (confirmed: boolean) => () => ({
    scenario_id: "inv",
    specification_ref: ref("specification", 1, "c"),
    statements: statements.map((item) =>
      confirmed && item.entry_id === "BR-001" ? { ...item, source: "ANSWERED", turn_index: 2 } : item,
    ),
  });

  it("shows the state the server returns after confirming", async () => {
    let confirmed = false;
    const calls = serve(
      scenarioHost(undefined, {
        read_statement_sources: () => sources(confirmed)(),
        confirm_statement: () => {
          confirmed = true;
          return {};
        },
      }),
    );
    open("/scenarios/inv/understand");
    fireEvent.click(await screen.findByRole("button", button));

    expect(await screen.findByText("Confirmed as it stands. No word was changed.")).toBeTruthy();
    const rules = within(await screen.findByRole("region", { name: "Rules" }));
    expect(await rules.findByText("Interview turn 3.")).toBeTruthy();
    expect(rules.queryByText("Not confirmed by a person")).toBeNull();
    expect(screen.queryByRole("button", button)).toBeNull();
    expect(calls.find((call) => call.operation === "confirm_statement")?.body).toMatchObject({
      version: 1,
      list_name: "business_rules",
      entry_id: "BR-001",
    });
  });

  it("shows an assumed direction in plain words, to be confirmed or corrected", async () => {
    const calls = serve(
      scenarioHost(undefined, {
        read_statement_sources: () => ({
          scenario_id: "inv",
          specification_ref: ref("specification", 1, "c"),
          statements: statements.map((item) =>
            item.entry_id === "INT-001" ? { ...item, source: "INFERRED" } : { ...item, source: "ANSWERED" },
          ),
        }),
        confirm_statement: () => ({}),
      }),
    );
    open("/scenarios/inv/understand");

    const systems = within(await screen.findByRole("region", { name: "Connected systems" }));
    expect(await systems.findByText("Not confirmed by a person")).toBeTruthy();
    expect(systems.getByText(/The scenario: only reads from it/)).toBeTruthy();
    expect(systems.queryByText(/INBOUND/i)).toBeNull();
    const before = within(screen.getByRole("region", { name: "Before you continue" }));
    expect(before.getByText("Mailbox (the scenario only reads from it)")).toBeTruthy();
    fireEvent.click(systems.getByRole("button", { name: /^Confirm as it stands/ }));
    await waitFor(() =>
      expect(calls.find((call) => call.operation === "confirm_statement")?.body).toMatchObject({
        list_name: "integrations_required",
        entry_id: "INT-001",
      }),
    );

    fireEvent.click(systems.getByRole("button", { name: /^This is wrong/ }));
    const options = within(systems.getByLabelText("The scenario")).getAllByRole("option");
    expect(options.map((option) => option.textContent)).toEqual([
      "choose",
      "only reads from it",
      "only writes to it",
      "reads from it and writes to it",
    ]);
  });

  it("shows a refusal beside the statement", async () => {
    serve(
      scenarioHost(undefined, {
        read_statement_sources: sources(false),
        confirm_statement: () => new Refusal(409, "sfx.persistence.conflict", "not the newest version"),
      }),
    );
    open("/scenarios/inv/understand");
    fireEvent.click(await screen.findByRole("button", button));

    const refusal = await screen.findByText("not the newest version");
    expect(screen.getByRole("button", button).closest("li")?.contains(refusal)).toBe(true);
  });

  it("sends nothing on a second click while the request runs", async () => {
    let answer: (value: unknown) => void = () => undefined;
    const calls = serve(
      scenarioHost(undefined, {
        read_statement_sources: sources(false),
        confirm_statement: () =>
          new Promise((resolve) => {
            answer = resolve;
          }),
      }),
    );
    open("/scenarios/inv/understand");
    const confirm = await screen.findByRole("button", button);
    fireEvent.click(confirm);
    fireEvent.click(confirm);

    await waitFor(() => expect(confirm.getAttribute("aria-disabled")).toBe("true"));
    expect(calls.filter((call) => call.operation === "confirm_statement")).toHaveLength(1);
    answer({});
    expect(await screen.findByText("Confirmed as it stands. No word was changed.")).toBeTruthy();
  });
});

describe("SCR-05 design", () => {
  it("holds the same content in the canvas and in the list, with the path to a person", async () => {
    serve(scenarioHost());
    open("/scenarios/inv/design");
    const canvas = await screen.findByRole("group", { name: "Design canvas" });
    const items = (root: Element) => [...root.querySelectorAll("li.node")].map((item) => item.textContent).sort();
    const drawn = items(canvas);

    expect(within(canvas).getByRole("region", { name: "Goes to a person" }).textContent).toContain("Amount differs");
    // Nothing composes a design by itself after a correction.
    expect(screen.getByText(/To change the design, publish a new version below/)).toBeTruthy();
    expect(screen.getByRole("button", { name: /^Publish the design version/ })).toBeTruthy();

    fireEvent.click(screen.getByLabelText("List"));

    expect(items(screen.getByRole("region", { name: "These cases go to a person" }).parentElement as Element)).toEqual(
      drawn,
    );
  });

  it("says in the list when no part of the design carries out a rule", async () => {
    const base = scenarioHost();
    serve({
      ...base,
      read_version: (body) => {
        const record = base["read_version"]?.(body);
        return String(body["artifact_id"]).endsWith(":blueprint")
          ? { ...(record as Record<string, unknown>), capability_bindings: [] }
          : record;
      },
    });
    open("/scenarios/inv/design");

    expect((await screen.findAllByText(/nothing carries this out yet/)).length).toBeGreaterThan(0);
  });

  it("says that no design exists", async () => {
    serve(scenarioHost(["problem-statement"]));
    open("/scenarios/inv/design");

    expect(await screen.findByText(/There is no design yet/)).toBeTruthy();
  });
});

describe("SCR-05 design form", () => {
  it("publishes a first version with only what the person says about each need", async () => {
    const calls = serve(
      scenarioHost(["problem-statement", "discovery", "specification"], {
        store_blueprint: () => ({ version: 1 }),
      }),
    );
    open("/scenarios/inv/design");

    // Nothing is preselected: no need is claimed before the person chooses.
    const rule = await screen.findByLabelText("How is it met: Unknown supplier is rejected");
    for (const control of screen.getAllByLabelText(/^How is it met/)) {
      expect((control as HTMLSelectElement).value).toBe("");
    }
    fireEvent.change(rule, { target: { value: "REUSE_AS_IS" } });
    const publish = screen.getByRole("button", { name: /^Publish the design version/ });
    expect(publish.getAttribute("aria-disabled")).toBe("true");
    fireEvent.change(screen.getByLabelText("Kind of part: Unknown supplier is rejected"), { target: { value: "tool" } });
    fireEvent.change(screen.getByLabelText("Name of the part: Unknown supplier is rejected"), {
      target: { value: "rules.check" },
    });
    fireEvent.change(screen.getByLabelText("How is it met: Booked invoice"), { target: { value: "NEW_REQUIRED" } });
    fireEvent.click(screen.getByRole("button", { name: "Add an agent" }));
    fireEvent.change(screen.getByLabelText("Agent 1: ID"), { target: { value: "matcher" } });
    fireEvent.change(screen.getByLabelText("Agent 1: what it does"), { target: { value: "matches" } });
    fireEvent.click(screen.getByRole("button", { name: "Add a tool" }));
    fireEvent.click(screen.getByRole("button", { name: "Remove tool 1" }));
    fireEvent.click(publish);

    expect(await screen.findByText("Design version 1 is published. It needs approval.")).toBeTruthy();
    expect(calls.find((call) => call.operation === "store_blueprint")?.body).toEqual({
      workspace_id: "ws-1",
      scenario_id: "inv",
      claims: [
        {
          requirement_id: "BR-001",
          resolution: "REUSE_AS_IS",
          kind: "tool",
          logical_id: "rules.check",
          source_id: null,
          evidence_ref: null,
        },
        {
          requirement_id: "OUT-001",
          resolution: "NEW_REQUIRED",
          kind: null,
          logical_id: null,
          source_id: null,
          evidence_ref: null,
        },
      ],
      agents: [{ agent_id: "matcher", role: "matches", lifecycle_state: "experimental" }],
      tools: [],
      configuration_refs: {},
      expected_version: 0,
      specification_version: 1,
    });
  });

  it("keeps the input over a visit elsewhere, but not over a newer version", async () => {
    const saved = { newer: false };
    const calls = serve(hostWithNewer("specification", saved));
    open("/scenarios/inv/design");
    fireEvent.change(await screen.findByLabelText("How is it met: Amount differs"), { target: { value: "NEW_REQUIRED" } });
    saved.newer = true;
    await comeBackTo("Design");

    expect(await screen.findByText(/The summary or the design changed after you started/)).toBeTruthy();
    expect((screen.getByLabelText("How is it met: Amount differs") as HTMLSelectElement).value).toBe("NEW_REQUIRED");
    fireEvent.click(screen.getByRole("button", { name: /^Publish the design version/ }));
    expect(calls.some((call) => call.operation === "store_blueprint")).toBe(false);

    click("Discard my input and start from the current version");
    expect((screen.getByLabelText("How is it met: Amount differs") as HTMLSelectElement).value).toBe("");
    expect(screen.queryByText(/The summary or the design changed after you started/)).toBeNull();
  });

  it("publishes the kept input on top of the newer version after the person decided so", async () => {
    const saved = { newer: false };
    const calls = serve({ ...hostWithNewer("specification", saved), store_blueprint: () => ({ version: 2 }) });
    open("/scenarios/inv/design");
    fireEvent.change(await screen.findByLabelText("How is it met: Amount differs"), { target: { value: "NEW_REQUIRED" } });
    saved.newer = true;
    await comeBackTo("Design");

    fireEvent.click(await screen.findByRole("button", { name: "Keep my input and use the newer version" }));
    expect((screen.getByLabelText("How is it met: Amount differs") as HTMLSelectElement).value).toBe("NEW_REQUIRED");
    // The previous design in this test names no part for this need, so the form asks for a decision.
    fireEvent.change(screen.getByLabelText("How is it met: Unknown supplier is rejected"), { target: { value: "NEW_REQUIRED" } });
    expect(screen.queryByText(/The summary or the design changed after you started/)).toBeNull();
    expect(screen.getByText(/Your input now stands on the newer version/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /^Publish the design version/ }));

    await waitFor(() => expect(calls.some((call) => call.operation === "store_blueprint")).toBe(true));
    const sent = calls.find((call) => call.operation === "store_blueprint")?.body;
    expect(sent?.["specification_version"]).toBe(2);
    expect(sent?.["claims"]).toContainEqual(expect.objectContaining({ resolution: "NEW_REQUIRED" }));
  });

  it("names a claim and tools that somebody else decided meanwhile, in words", async () => {
    const saved = { newer: false };
    const base = hostWithNewer("blueprint", saved, {
      tool_allowlist: [{ tool_id: "tool:core:rules.check", side_effect: "READ" }],
    });
    serve({
      ...base,
      read_version: (body) => {
        const record = base["read_version"]?.(body) as Record<string, unknown> | undefined;
        const other = { requirement_id: "BR-001", capability_id: "tool:core:rules.check", resolution: "EXTEND" };
        return saved.newer && record && "resolutions" in record ? { ...record, resolutions: [other] } : record;
      },
    });
    open("/scenarios/inv/design");
    fireEvent.change(await screen.findByLabelText("How is it met: Unknown supplier is rejected"), {
      target: { value: "NEW_REQUIRED" },
    });
    click("Add a tool");
    fireEvent.change(screen.getByLabelText("Tool 1: ID"), { target: { value: "mine" } });
    saved.newer = true;
    await comeBackTo("Design");
    fireEvent.click(await screen.findByRole("button", { name: "Keep my input and use the newer version" }));

    expect(
      screen.getByText(
        "Unknown supplier is rejected (the newer version says: To be extended with new code; " +
          "Tool rules.check; source core)",
      ),
    ).toBeTruthy();
    expect(screen.getByText("Tools (the newer version says: tool:core:rules.check: Reads)")).toBeTruthy();
  });

  it("does not take a choice that was taken back for a change", async () => {
    const saved = { newer: false };
    const base = hostWithNewer("blueprint", saved);
    serve({
      ...base,
      read_version: (body) => {
        const record = base["read_version"]?.(body) as Record<string, unknown> | undefined;
        const other = { requirement_id: "BR-001", capability_id: "tool:core:rules.check", resolution: "EXTEND" };
        return record && "resolutions" in record ? { ...record, resolutions: saved.newer ? [other] : [] } : record;
      },
    });
    open("/scenarios/inv/design");
    const how = () => screen.getByLabelText("How is it met: Unknown supplier is rejected") as HTMLSelectElement;
    await screen.findByLabelText("How is it met: Unknown supplier is rejected");
    fireEvent.change(how(), { target: { value: "NEW_REQUIRED" } });
    fireEvent.change(how(), { target: { value: "" } });
    saved.newer = true;
    await comeBackTo("Design");
    fireEvent.click(await screen.findByRole("button", { name: "Keep my input and use the newer version" }));

    expect(how().value).toBe("EXTEND");
    expect(screen.queryByText(/the newer version says/)).toBeNull();
  });

  it("keeps what the person wrote on while the design was being published", async () => {
    let finish = () => {};
    const stored = new Promise<void>((resolve) => (finish = resolve));
    serve(
      scenarioHost(["problem-statement", "discovery", "specification"], {
        store_blueprint: () => stored.then(() => ({ version: 1 })),
      }),
    );
    open("/scenarios/inv/design");
    fireEvent.change(await screen.findByLabelText("How is it met: Booked invoice"), { target: { value: "NEW_REQUIRED" } });
    click(/^Publish the design version/);
    fireEvent.change(screen.getByLabelText("How is it met: Amount differs"), { target: { value: "NEW_REQUIRED" } });
    finish();

    expect(await screen.findByText("Design version 1 is published. It needs approval.")).toBeTruthy();
    expect((screen.getByLabelText("How is it met: Amount differs") as HTMLSelectElement).value).toBe("NEW_REQUIRED");
  });

  it("starts a later version from the previous design", async () => {
    serve(scenarioHost());
    open("/scenarios/inv/design");

    const rule = await screen.findByLabelText("How is it met: Unknown supplier is rejected");
    expect((rule as HTMLSelectElement).value).toBe("REUSE_AS_IS");
    const open_ = screen.getByLabelText("How is it met: Amount differs") as HTMLSelectElement;
    expect(open_.value).toBe("");
  });
});

describe("SCR-05 a later design version", () => {
  const evidence = { ...ref("evidence", 1, "9") };
  const claims = (calls: { operation: string; body: Record<string, unknown> }[]) =>
    calls.find((call) => call.operation === "store_blueprint")?.body["claims"] as Record<string, unknown>[];
  const withEvidence = (extra: Handlers = {}) => {
    const base = scenarioHost(undefined, { store_blueprint: () => ({ version: 2 }), ...extra });
    return serve({
      ...base,
      read_version: (body) => {
        const record = base["read_version"]?.(body) as Record<string, unknown> | undefined;
        return record && "resolutions" in record
          ? {
              ...record,
              resolutions: (record["resolutions"] as object[]).map((item) => ({ ...item, evidence_ref: evidence })),
            }
          : record;
      },
    });
  };

  it("drops the evidence of a part when another part is named", async () => {
    const calls = withEvidence();
    open("/scenarios/inv/design");
    await screen.findByLabelText("How is it met: Unknown supplier is rejected");
    fireEvent.change(screen.getByLabelText("Kind of part: Unknown supplier is rejected"), { target: { value: "tool" } });
    fireEvent.change(screen.getByLabelText("Name of the part: Unknown supplier is rejected"), {
      target: { value: "rules.other" },
    });
    click(/^Publish the design version/);

    await screen.findByText("Design version 2 is published. It needs approval.");
    expect(claims(calls).find((item) => item["requirement_id"] === "BR-001")).toMatchObject({
      logical_id: "rules.other",
      evidence_ref: null,
    });
  });

  it.each(["specification", "blueprint"])("publishes nothing when the %s changed elsewhere", async (kind) => {
    const list = scenarioHost().list_versions;
    const calls = withEvidence({
      list_versions: (body) =>
        String(body["artifact_id"]).endsWith(`:${kind}`)
          ? { versions: [{ artifact_ref: ref(kind, 2, "7") }], next_after_version: null }
          : list?.(body),
    });
    open("/scenarios/inv/design");
    await screen.findByLabelText("How is it met: Unknown supplier is rejected");
    fireEvent.change(screen.getByLabelText("Kind of part: Unknown supplier is rejected"), { target: { value: "tool" } });
    fireEvent.change(screen.getByLabelText("Name of the part: Unknown supplier is rejected"), {
      target: { value: "rules.engine" },
    });
    click(/^Publish the design version/);

    expect(await screen.findByText(new RegExp(`The ${kindWords(kind).toLowerCase()} changed after this page was loaded`))).toBeTruthy();
    expect(calls.some((call) => call.operation === "store_blueprint")).toBe(false);
  });
});

describe("Help", () => {
  it("says it needs a workspace instead of loading for ever", async () => {
    serve({});
    open("/help", "");
    expect(await screen.findByText(/The service needs a workspace ID/)).toBeTruthy();
    expect(screen.queryByText("Loading the steps")).toBeNull();
  });
});

describe("SCR-06 configure", () => {
  it("says what is a test fixture and has no secret field", async () => {
    serve(scenarioHost());
    open("/scenarios/inv/configure");

    expect(await screen.findByText(/Every system already has a test connection/)).toBeTruthy();
    expect(screen.getAllByText(/Test fixture: invented data/).length).toBeGreaterThan(0);
    expect(screen.getByText("secretref:lab/mail")).toBeTruthy();
    expect(document.querySelector("input[type=password]")).toBeNull();
  });

  it("does not send a typed secret", async () => {
    const calls = serve(scenarioHost());
    open("/scenarios/inv/configure");
    fireEvent.change(await screen.findByLabelText("Secret reference (optional)"), { target: { value: "hunter2" } });
    click("Save connections");

    expect(screen.getByText(/takes only a reference/)).toBeTruthy();
    expect(calls.some((call) => call.operation === "store_integration_plan")).toBe(false);
  });

  it.each([
    ["mail-fixture", [{ name: "mail_ref", secret_ref: "secretref:lab/mail" }]],
    ["other-fixture", []],
  ])("sends the stored references only to the adapter they belong to: %s", async (adapter, references) => {
    const calls = serve(scenarioHost());
    open("/scenarios/inv/configure");
    fireEvent.change(await screen.findByLabelText("Adapter name"), { target: { value: adapter } });
    click("Save connections");

    await waitFor(() => expect(calls.some((call) => call.operation === "store_integration_plan")).toBe(true));
    const sent = calls.find((call) => call.operation === "store_integration_plan")?.body;
    expect(sent?.["integrations"]).toMatchObject([{ adapter_ref: adapter, secret_refs: references }]);
  });

  it("says what is stored with the adapter as long as it is the same adapter", async () => {
    serve(scenarioHost());
    open("/scenarios/inv/configure");
    const adapter = await screen.findByLabelText("Adapter name");
    expect(screen.getByText(/Stored with this adapter and kept: secret reference mail_ref: secretref:lab\/mail/)).toBeTruthy();
    fireEvent.change(adapter, { target: { value: "other-fixture" } });
    expect(screen.queryByText(/Stored with this adapter and kept/)).toBeNull();
  });

  it("never repeats what was typed as the name of a secret reference", async () => {
    const saved = { newer: false };
    serve(hostWithNewer("integration-plan", saved));
    open("/scenarios/inv/configure");
    const type = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
    await screen.findByLabelText("Adapter name");
    type("Adapter name", "my-fixture");
    type("Secret reference name (optional)", "hunter2");
    type("Secret reference (optional)", "secretref:lab/mine");
    saved.newer = true;
    await comeBackTo("Configure");
    fireEvent.click(await screen.findByRole("button", { name: "Keep my input and use the newer version" }));
    expect(document.body.textContent).not.toContain("hunter2");
  });

  it("does not hand the stored references to another kind of connection", async () => {
    const calls = serve(scenarioHost());
    open("/scenarios/inv/configure");
    fireEvent.change(await screen.findByLabelText("Connect to"), { target: { value: "STUB_HTTP" } });
    click("Save connections");

    await waitFor(() => expect(calls.some((call) => call.operation === "store_integration_plan")).toBe(true));
    const sent = calls.find((call) => call.operation === "store_integration_plan")?.body;
    expect(sent?.["integrations"]).toMatchObject([{ kind: "STUB_HTTP", adapter_ref: "mail-fixture", secret_refs: [] }]);
  });

  it("does not replace settings that were saved elsewhere meanwhile", async () => {
    const list = scenarioHost().list_versions;
    const calls = serve(
      scenarioHost(undefined, {
        list_versions: (body) =>
          String(body["artifact_id"]).endsWith(":integration-plan")
            ? { versions: [{ artifact_ref: ref("integration-plan", 2, "7") }], next_after_version: null }
            : list?.(body),
      }),
    );
    open("/scenarios/inv/configure");
    await screen.findByLabelText("Adapter name");
    click("Save connections");

    expect(await screen.findByText(/The connection settings changed after this page was loaded/)).toBeTruthy();
    expect(calls.some((call) => call.operation === "store_integration_plan")).toBe(false);
  });

  it("does not put old input over settings saved elsewhere while the person was on another page", async () => {
    const saved = { newer: false };
    const calls = serve(hostWithNewer("integration-plan", saved));
    open("/scenarios/inv/configure");
    fireEvent.change(await screen.findByLabelText("Adapter name"), { target: { value: "my-fixture" } });
    saved.newer = true;
    await comeBackTo("Configure");

    expect(await screen.findByText(/The design or the connection settings changed after you started/)).toBeTruthy();
    expect((screen.getByLabelText("Adapter name") as HTMLInputElement).value).toBe("my-fixture");
    click("Save connections");
    expect(calls.some((call) => call.operation === "store_integration_plan")).toBe(false);

    click("Discard my input and show the current settings");
    expect((screen.getByLabelText("Adapter name") as HTMLInputElement).value).toBe("mail-fixture");
    click("Save connections");
    await waitFor(() => expect(calls.some((call) => call.operation === "store_integration_plan")).toBe(true));
    expect(calls.find((call) => call.operation === "store_integration_plan")?.body["expected_version"]).toBe(2);
  });

  it("saves the kept input on top of the newer settings after the person decided so", async () => {
    const saved = { newer: false };
    const calls = serve(hostWithNewer("integration-plan", saved));
    open("/scenarios/inv/configure");
    fireEvent.change(await screen.findByLabelText("Adapter name"), { target: { value: "my-fixture" } });
    saved.newer = true;
    click("Save connections");
    expect(await screen.findByText(/The design or the connection settings changed after you started/)).toBeTruthy();

    click("Keep my input and use the newer version");
    expect((screen.getByLabelText("Adapter name") as HTMLInputElement).value).toBe("my-fixture");
    click("Save connections");
    await waitFor(() => expect(calls.some((call) => call.operation === "store_integration_plan")).toBe(true));
    const sent = calls.find((call) => call.operation === "store_integration_plan")?.body;
    expect(sent?.["expected_version"]).toBe(2);
    expect(sent?.["integrations"]).toMatchObject([{ adapter_ref: "my-fixture" }]);
  });

  it.each([
    ["other-fixture", ""],
    ["mail-fixture", "secretref:lab/mine"],
  ])("names what somebody else stored with the connection meanwhile: %s %s", async (adapter, reference) => {
    const saved = { newer: false };
    const theirs = { name: "mail_ref", secret_ref: "secretref:lab/theirs" };
    const calls = serve(
      hostWithNewer("integration-plan", saved, {
        integrations: [{ ...plan.integrations[0], settings: { folder: "in" }, secret_refs: [theirs] }],
      }),
    );
    open("/scenarios/inv/configure");
    fireEvent.change(await screen.findByLabelText("Adapter name"), { target: { value: adapter } });
    if (reference) {
      fireEvent.change(screen.getByLabelText("Secret reference name (optional)"), { target: { value: "mail_ref" } });
      fireEvent.change(screen.getByLabelText("Secret reference (optional)"), { target: { value: reference } });
    }
    saved.newer = true;
    await comeBackTo("Configure");
    fireEvent.click(await screen.findByRole("button", { name: "Keep my input and use the newer version" }));

    expect(
      screen.getByText(
        /adapter mail-fixture; stored with it: secret reference mail_ref: secretref:lab\/theirs, setting folder: in\)$/,
      ),
    ).toBeTruthy();
    click("Save connections");
    await waitFor(() => expect(calls.some((call) => call.operation === "store_integration_plan")).toBe(true));
  });

  it("does not name the stored references of the former adapter with the new one", async () => {
    const saved = { newer: false };
    const base = hostWithNewer("integration-plan", saved);
    const other = { integration_id: "INT-002", purpose: "Archive", direction: "OUTBOUND" };
    serve({
      ...base,
      read_version: (body) => {
        const record = base["read_version"]?.(body) as Record<string, unknown> | undefined;
        return saved.newer && record && "integrations_required" in record ? { ...record, integrations_required: [other] } : record;
      },
    });
    open("/scenarios/inv/configure");
    fireEvent.change(await screen.findByLabelText("Adapter name"), { target: { value: "my-fixture" } });
    saved.newer = true;
    await comeBackTo("Configure");
    fireEvent.click(await screen.findByRole("button", { name: "Keep my input and use the newer version" }));

    expect(screen.getByText(/you had: .*adapter my-fixture\)$/)).toBeTruthy();
  });

  it("takes the newer settings where the person named the same adapter and nothing else", async () => {
    const saved = { newer: false };
    const theirs = [{ name: "mail_ref", secret_ref: "secretref:lab/theirs" }];
    const calls = serve(
      hostWithNewer("integration-plan", saved, {
        integrations: [{ ...plan.integrations[0], adapter_ref: "my-fixture", secret_refs: theirs }],
      }),
    );
    open("/scenarios/inv/configure");
    fireEvent.change(await screen.findByLabelText("Adapter name"), { target: { value: "my-fixture " } });
    saved.newer = true;
    await comeBackTo("Configure");
    fireEvent.click(await screen.findByRole("button", { name: "Keep my input and use the newer version" }));

    expect(screen.queryByText(/the newer version says/)).toBeNull();
    click("Save connections");
    await waitFor(() => expect(calls.some((call) => call.operation === "store_integration_plan")).toBe(true));
    expect(calls.find((call) => call.operation === "store_integration_plan")?.body["integrations"]).toMatchObject([
      { adapter_ref: "my-fixture", secret_refs: theirs },
    ]);
  });

  it("keeps what the person wrote on while the connections were being saved", async () => {
    let finish = () => {};
    const stored = new Promise<void>((resolve) => (finish = resolve));
    serve(scenarioHost(undefined, { store_integration_plan: () => stored.then(() => ({ ...plan, version: 2 })) }));
    open("/scenarios/inv/configure");
    fireEvent.change(await screen.findByLabelText("Adapter name"), { target: { value: "first" } });
    click("Save connections");
    await waitFor(() => expect(screen.getByText("Working…")).toBeTruthy());
    fireEvent.change(screen.getByLabelText("Adapter name"), { target: { value: "second" } });
    finish();

    expect(await screen.findByText(/The design or the connection settings changed after you started/)).toBeTruthy();
    expect((screen.getByLabelText("Adapter name") as HTMLInputElement).value).toBe("second");
  });

  it("marks an unbound system as the open choice and saves for the current design", async () => {
    const calls = serve(
      scenarioHost(["problem-statement", "specification", "blueprint"], {
        store_integration_plan: () => new Refusal(422, "sfx.integration.kind", "That adapter is not allowed."),
      }),
    );
    open("/scenarios/inv/configure");

    expect(await screen.findByText("Not connected yet: an open choice")).toBeTruthy();

    fireEvent.change(screen.getByLabelText("Connect to"), { target: { value: "STUB_HTTP" } });
    fireEvent.change(screen.getByLabelText("Adapter name"), { target: { value: "stub-1" } });
    click("Save connections");

    expect(await screen.findByText("That adapter is not allowed.")).toBeTruthy();
    expect(calls.at(-1)?.body["blueprint_ref"]).toEqual(ref("blueprint", 1, "e"));
  });
});

describe("SCR-05 design in Polish", () => {
  const polish = () => vi.spyOn(navigator, "languages", "get").mockReturnValue(["pl-PL"]);
  afterEach(() => vi.restoreAllMocks());

  it("walks the design and publishes a version with the same request as in English", async () => {
    polish();
    const calls = serve(
      scenarioHost(["problem-statement", "discovery", "specification"], { store_blueprint: () => ({ version: 1 }) }),
    );
    open("/scenarios/inv/design");

    const rule = await screen.findByLabelText("Sposób realizacji: Unknown supplier is rejected");
    expect(screen.getByRole("heading", { level: 1, name: "Projekt" })).toBeTruthy();
    fireEvent.change(rule, { target: { value: "REUSE_AS_IS" } });
    fireEvent.change(screen.getByLabelText("Rodzaj elementu: Unknown supplier is rejected"), {
      target: { value: "tool" },
    });
    fireEvent.change(screen.getByLabelText("Nazwa elementu: Unknown supplier is rejected"), {
      target: { value: "rules.check" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^Opublikuj wersję projektu/ }));

    expect(await screen.findByText("Opublikowano wersję projektu 1. Wymaga zatwierdzenia.")).toBeTruthy();
    expect(calls.find((call) => call.operation === "store_blueprint")?.body["claims"]).toEqual([
      {
        requirement_id: "BR-001",
        resolution: "REUSE_AS_IS",
        kind: "tool",
        logical_id: "rules.check",
        source_id: null,
        evidence_ref: null,
      },
    ]);
  });

  it("says in Polish that a design cannot be read", async () => {
    polish();
    serve(scenarioHost(undefined, { read_version: () => new Refusal(503, "sfx.port.unavailable", "The store is down.") }));
    open("/scenarios/inv/design");

    const alerts = await screen.findAllByRole("alert");
    expect(alerts[0]?.textContent).toContain("Potrzebna usługa jest niedostępna. Spróbuj później.");
    expect(screen.queryByRole("group", { name: "Schemat projektu" })).toBeNull();
  });
});

describe("SCR-14 resume", () => {
  it("shows the saved step and what changed since", async () => {
    serve(
      scenarioHost(undefined, {
        resume_session: () => ({
          version: 1,
          canonical_digest: digest("8"),
          current_stage: "UNDERSTAND",
          created_at: "2026-12-01T09:00:00.000000Z",
          created_by: summary.last_actor,
          door: "IDE",
          pending_question_ids: [],
          resume_cursor: null,
          active_artifact_refs: [ref("discovery", 1, "0")],
        }),
      }),
    );
    open("/scenarios/inv");

    await waitFor(() => expect(screen.getByRole("link", { name: "Resume at Understand" })).toBeTruthy());
    expect(screen.getByText("interview record: version 1 then, version 2 now")).toBeTruthy();
  });

  it("says when no session was saved", async () => {
    serve(scenarioHost(undefined, { resume_session: () => new Refusal(404, "sfx.persistence.not_found", "none") }));
    open("/scenarios/inv");

    expect(await screen.findByText(/No session was saved/)).toBeTruthy();
    for (const step of ["Describe", "Approve", "Build", "Test", "Improve"]) {
      expect(screen.getByRole("link", { name: `Open ${step}` })).toBeTruthy();
    }
  });
});
