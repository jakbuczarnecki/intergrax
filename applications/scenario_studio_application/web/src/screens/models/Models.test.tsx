import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { Schemas } from "../shared/api";
import { click, installDom, refuse, renderSignedIn, type, type Handlers } from "../testHarness";
import { LanguageModels } from "./Models";
import { LanguageProvider } from "../../language/context";
import { shownCodes } from "../shared/testing/codes";

installDom();

const connection = {
  connection_id: "local",
  provider: "ollama",
  endpoint: null,
  key_reference: null,
  data_classes: ["INTERNAL" as const],
  timeout_seconds: 120,
  max_retries: 2,
  max_output_tokens: 1024,
};

const view = (more: Partial<Schemas["ModelConfigurationView"]> = {}): Schemas["ModelConfigurationView"] => ({
  workspace_id: "ws-1",
  version: 2,
  connections: [connection],
  assignments: [],
  effective: [{ purpose: "DISCOVERY", source: "NONE", models: [] }],
  history: [
    {
      version: 2,
      changed_at: "2027-01-01T10:00:00.000000Z",
      changed_by: { principal_id: "anna", actor_kind: "HUMAN" },
      change: "CONNECTION_SET",
      changed_target: "local",
    },
  ],
  providers: [{ provider: "ollama", local: true, default_key_reference: null, known_models: ["llama3.1:8b"] }],
  purposes: ["DISCOVERY"],
  data_classes: ["PUBLIC", "INTERNAL", "CONFIDENTIAL", "RESTRICTED"],
  can_change: true,
  cost: "NOT_MEASURED",
  ...more,
});

const show = (handlers: Handlers, more: Partial<Schemas["ModelConfigurationView"]> = {}) =>
  renderSignedIn(<LanguageModels />, { model_configuration: () => view(more), ...handlers });

const ready = () => screen.findByRole("heading", { name: "Models in use" });

const sent = (calls: ReturnType<typeof show>, operation: string) =>
  calls.filter((call) => call.operation === operation).map((call) => call.body);

const tick = (name: string) => fireEvent.click(screen.getByRole("checkbox", { name }));

describe("Language models", () => {
  it("adds a provider against the version that was read, with a key reference only", async () => {
    const calls = show({ model_configure: () => ({}) });
    await ready();

    type("Name", "second");
    type("Provider", "ollama");
    type("Key reference", "OLLAMA_API_KEY");
    click("Store provider");
    expect(sent(calls, "model_configure")).toEqual([]);
    tick("Internal");
    click("Store provider");

    expect(await screen.findByText("The provider second is stored.")).toBeTruthy();
    expect(sent(calls, "model_configure")[0]).toMatchObject({
      action: "SET_CONNECTION",
      expected_version: 2,
      connection: { connection_id: "second", provider: "ollama", key_reference: "OLLAMA_API_KEY", data_classes: ["INTERNAL"] },
    });
  });

  it("says in words why a connection test failed", async () => {
    show({
      model_test: () => ({ connection_id: "local", model: "none:1b", passed: false, cause: "MODEL_NOT_FOUND" }),
    });
    await ready();

    type("Model to test at local", "none:1b");
    click("Test connection");

    expect(await screen.findByText(/The test of none:1b failed. The provider has no such model/)).toBeTruthy();
    expect(screen.queryByText(/MODEL_NOT_FOUND/)).toBeNull();
  });

  it("assigns a model and its replacement in the order given", async () => {
    const calls = show({ model_configure: () => ({}) });
    await ready();

    type("Model: provider", "local");
    type("Model: model name", "llama3.1:8b");
    type("First replacement: provider", "local");
    type("First replacement: model name", "qwen2:7b");
    click("Test and assign");

    expect(await screen.findByText(/answered a test and is assigned/)).toBeTruthy();
    expect(sent(calls, "model_configure")[0]).toMatchObject({
      action: "ASSIGN",
      purpose: "DISCOVERY",
      choices: [
        { connection_id: "local", model: "llama3.1:8b" },
        { connection_id: "local", model: "qwen2:7b" },
      ],
    });
  });

  it("shows the refusal of the service as it is", async () => {
    show({
      model_configure: () => refuse("sfx.model.test_failed", "llama9 did not pass the connection test", 422),
    });
    await ready();

    type("Model: provider", "local");
    type("Model: model name", "llama9");
    click("Test and assign");

    expect(await screen.findByText("llama9 did not pass the connection test")).toBeTruthy();
  });

  it("shows the models in use with their order, source and history, and removes an assignment", async () => {
    const model = { connection_id: "local", provider: "ollama", model: "llama3.1:8b", local: true, key_reference: null };
    const calls = show(
      { model_configure: () => ({}) },
      {
        effective: [
          {
            purpose: "DISCOVERY",
            source: "CONFIGURATION",
            models: [
              { ...model, data_classes: ["INTERNAL", "PUBLIC"] },
              { ...model, model: "qwen2:7b", data_classes: ["INTERNAL"] },
            ],
          },
        ],
      },
    );
    await ready();

    expect(screen.getByText("llama3.1:8b (ollama), then qwen2:7b (ollama)")).toBeTruthy();
    expect(screen.getByText("Chosen here")).toBeTruthy();
    expect(screen.getByText("Provider stored: local")).toBeTruthy();
    expect(screen.getByText("anna (person)")).toBeTruthy();
    click("Remove assignment");
    expect(await screen.findByText("The assignment is removed.")).toBeTruthy();
    expect(sent(calls, "model_configure")[0]).toMatchObject({ action: "UNASSIGN", purpose: "DISCOVERY" });
  });

  it("removes a provider", async () => {
    const calls = show({ model_configure: () => ({}) });
    await ready();

    click("Remove local");

    expect(await screen.findByText("The provider local is removed.")).toBeTruthy();
    expect(sent(calls, "model_configure")[0]).toMatchObject({ action: "REMOVE_CONNECTION", connection_id: "local" });
  });

  it("lets a person without the role read but not change or test", async () => {
    const calls = show({}, { can_change: false });
    await ready();

    type("Model to test at local", "llama3.1:8b");
    click(/Test connection/);
    click(/Remove local/);

    expect(screen.getAllByText("Changing and testing need the administrator role of this workspace.").length)
      .toBeGreaterThan(1);
    expect(calls.map((call) => call.operation)).toEqual(["model_configuration"]);
  });
});

describe("Language models with the values the service writes", () => {
  it("shows none of them as a code", async () => {
    const history = (["CONNECTION_SET", "CONNECTION_REMOVED", "PURPOSE_ASSIGNED", "PURPOSE_UNASSIGNED"] as const).map(
      (change, index) => ({
        version: index + 1,
        changed_at: "2027-01-01T10:00:00.000000Z",
        changed_by: { principal_id: "anna", actor_kind: "HUMAN" as const },
        change,
        changed_target: change.startsWith("PURPOSE_") ? "DISCOVERY" : "local",
      }),
    );
    show({}, { history });
    await ready();

    expect(shownCodes()).toEqual([]);
  });
});

describe("Language models in Polish", () => {
  it("stores a provider and says in Polish why a test failed", async () => {
    vi.spyOn(navigator, "languages", "get").mockReturnValue(["pl-PL"]);
    const failed = { connection_id: "local", model: "llama3.1:8b", passed: false, cause: "CONNECTION" };
    renderSignedIn(
      <LanguageProvider>
        <LanguageModels />
      </LanguageProvider>,
      { model_configuration: () => view(), model_configure: () => ({}), model_test: () => failed },
    );
    await screen.findByRole("heading", { name: "Używane modele" });
    expect(screen.getByText("120 s, 2 ponowienia, 1024 tokeny na odpowiedź")).toBeTruthy();

    type("Nazwa", "second");
    type("Dostawca", "ollama");
    tick("Wewnętrzne");
    click("Zapisz dostawcę");
    expect(await screen.findByText("Dostawcę second zapisano.")).toBeTruthy();

    type("Model do sprawdzenia u dostawcy local", "llama3.1:8b");
    click("Sprawdź połączenie");
    expect(await screen.findByText(/Test modelu llama3\.1:8b się nie udał\. Brak połączenia z dostawcą\./)).toBeTruthy();
  });
});
