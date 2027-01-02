import { fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LanguageProvider } from "../../language/context";
import type { Schemas } from "../shared/api";
import { shownCodes } from "../shared/testing/codes";
import { click, installDom, refuse, renderSignedIn, type Handlers } from "../testHarness";
import { CustomerMap } from "./CustomerMap";

installDom();

const digest = (char: string) => `sha256:${char.repeat(64)}`;

const scenario = (id: string, more: Partial<Schemas["RegisteredScenario"]> = {}): Schemas["RegisteredScenario"] => ({
  scenario_id: id,
  package_id: id,
  package_version: "0.1.0",
  lifecycle_state: "SPECIFIED",
  listing_state: "listed",
  retired: false,
  customer_owner: null,
  needs: null,
  produces: [{ item_id: "report", description: "A report" }],
  deployments: [{ deployment_id: "dep-1", environment_class: "LAB" }],
  integrations: [],
  ...more,
});

const link: Schemas["MapLink"] = {
  user_scenario_id: "pay",
  source_scenario_id: "inv",
  output_id: "report",
  kind: "RESULT",
  meaning: "The checked invoices",
  input_id: "IN-1",
  state: "SOURCE_SUSPENDED",
  reason: "dep-1 of the source is suspended; a person resumes it",
  user_declaration_version: 1,
  source_declaration_version: 1,
  source_package_versions: [],
};

const effect: Schemas["MapResult"] = {
  scenario_id: "inv",
  kind: "VALUE_MEASURED",
  artifact_ref: { artifact_id: "sfx:inv:value-report", version: 2, canonical_digest: digest("c"), schema_id: "sfx.scenario_value_report.v1" },
  outcome: null,
};

const page = (more: Partial<Schemas["CustomerMapPageView"]> = {}): Schemas["CustomerMapPageView"] => ({
  schema_version: "sfx.customer_map_page.v1",
  map_digest: digest("d"),
  complete: true,
  scenarios: [scenario("inv"), scenario("pay", { retired: true, listing_state: "retired" })],
  links: [link],
  results: [effect],
  uncovered_needs: [
    {
      opportunity_id: "opp-1",
      state: "NEW",
      found_by: ["inv"],
      findings: [
        { scenario_id: "inv", run_id: "run-1", finding_id: "f-1", line_id: "l-1", finding_digest: digest("a") },
      ],
      amounts: [{ currency: "EUR", amount: "15" }],
    },
  ],
  terms: [{ term_id: "invoice", scenario_ids: ["inv"], open_conflict: true }],
  gaps: [{ scenario_id: "pay", source: "CONNECTION", code: "sfx.register.x", detail: "no connection record" }],
  next_after_scenario_id: null,
  ...more,
});

const history = (more: Partial<Schemas["RediagnosisRequest"]> = {}) =>
  ({
    version: 1,
    attempt: 1,
    earlier_run_id: "run-1",
    refused_run_id: null,
    refused_reason: null,
    ...more,
  }) as Schemas["RediagnosisRequest"];

const view = (more: Partial<Schemas["RediagnosisView"]> = {}): Schemas["RediagnosisView"] => ({
  schema_version: "sfx.rediagnosis_view.v1",
  history: [],
  comparison: null,
  next_after_version: null,
  ...more,
});

const show = (handlers: Handlers = {}) =>
  renderSignedIn(
    <LanguageProvider>
      <CustomerMap />
    </LanguageProvider>,
    { read_customer_map: () => page(), ...handlers },
  );

const repeat = async () => {
  await screen.findByRole("img");
  click(/^Repeat the diagnosis/);
};

describe("Customer map", () => {
  it("draws the picture and says the same in tables, with what is withdrawn or suspended and why", async () => {
    show();
    await screen.findByRole("img");
    const stopped = screen.getByRole("region", { name: "Suspended or withdrawn" });
    expect(within(stopped).getByText(/this version is withdrawn/)).toBeTruthy();
    expect(within(stopped).getByText(/The source is suspended/)).toBeTruthy();
    expect(within(stopped).getByText(/a person resumes it/)).toBeTruthy();
    for (const caption of ["Scenarios and their processes", "Links between scenarios", "Needs without a scenario"]) {
      expect(screen.getByRole("table", { name: caption })).toBeTruthy();
    }
    expect(screen.getByText("f-1 (run-1)")).toBeTruthy();
    expect(screen.getByText(/A person who owns a using scenario/)).toBeTruthy();
    expect(shownCodes()).toEqual([]);
  });

  it("reads every page and refuses a map that changed in between", async () => {
    const calls = show({
      read_customer_map: (body) =>
        body.after_scenario_id ? page({ map_digest: digest("e") }) : page({ next_after_scenario_id: "inv" }),
    });
    await screen.findByText(/The map changed while it was read/);
    expect(calls).toHaveLength(2);
  });

  it("says that the map is empty or incomplete", async () => {
    show({
      read_customer_map: () =>
        page({ complete: false, scenarios: [], links: [], results: [], uncovered_needs: [], terms: [] }),
    });
    expect(await screen.findByText("Nothing to map yet")).toBeTruthy();
    expect(screen.getByText(/The map is incomplete/)).toBeTruthy();
  });

  it("shows a refusal", async () => {
    show({ read_customer_map: () => refuse("sfx.approval.not_permitted", "You may not read this.", 403) });
    expect(await screen.findByText(/You may not read this|not permitted/i)).toBeTruthy();
  });

  it("asks for the diagnosis after a measured effect, with the deployment of that scenario", async () => {
    const calls = show({
      read_rediagnosis: () => view(),
      request_rediagnosis: () => history(),
    });
    await repeat();
    await screen.findByText("Nothing was asked for yet.");
    click(/^Ask for the diagnosis/);
    await screen.findByText("The repeated diagnosis was asked for.");
    expect(calls.find((call) => call.operation === "request_rediagnosis")?.body).toMatchObject({
      effect_scenario_id: "inv",
      diagnosis_scenario_id: "inv",
      deployment_id: "dep-1",
      effect_ref: effect.artifact_ref,
    });
  });

  it("cannot ask without a deployment and says why", async () => {
    show({
      read_customer_map: () => page({ scenarios: [scenario("inv", { deployments: [] })] }),
      read_rediagnosis: () => view(),
    });
    await repeat();
    expect(screen.getByRole("button", { name: /^Ask for the diagnosis/ }).getAttribute("aria-disabled")).toBe("true");
  });

  it("shows that nothing new is a complete result", async () => {
    show({
      read_rediagnosis: () =>
        view({
          history: [history()],
          comparison: {
            nothing_new: true,
            same_rules: false,
            statement: "nothing new",
            items: [
              {
                status: "NOT_COMPARABLE",
                reason: "the runs used different rules",
                earlier_findings: [],
                later_findings: [],
                earlier_amounts: [{ currency: "EUR", amount: "10" }],
                later_amounts: [],
              },
            ],
          } as unknown as Schemas["DiagnosisDelta"],
        }),
    });
    await repeat();
    expect(await screen.findByText(/This is a complete result/)).toBeTruthy();
    expect(screen.getByText("Not comparable")).toBeTruthy();
    expect(screen.getByText("the runs used different rules")).toBeTruthy();
    expect(shownCodes()).toEqual([]);
  });

  it("shows why a request or a comparison was refused", async () => {
    show({
      read_rediagnosis: () => view({ history: [history({ refused_run_id: "run-2", refused_reason: "no export" })] }),
      compare_rediagnosis: () => refuse("sfx.diagnosis.not_ready", "the repeated run has not finished", 409),
    });
    await repeat();
    expect(await screen.findByText(/Refused: no export/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /^Compare with the earlier result/ }));
    expect(await screen.findByText(/has not finished/)).toBeTruthy();
  });
});
