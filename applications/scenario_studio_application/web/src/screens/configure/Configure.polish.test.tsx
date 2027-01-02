// The Polish walk of the screen: its main path and one state of error.
import { fireEvent, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { installDom } from "../testHarness";
import { open, Refusal, scenarioHost, serve } from "../shared/testing/host";

installDom();

beforeEach(() => {
  vi.spyOn(navigator, "languages", "get").mockReturnValue(["pl-PL"]);
});

const fill = async (label: string, value: string) =>
  fireEvent.change(await screen.findByLabelText(label), { target: { value } });

describe("Configure in Polish", () => {
  it("shows the connections and says in Polish why they cannot be saved", async () => {
    serve(scenarioHost(undefined));
    open("/scenarios/inv/configure");
    expect(await screen.findByRole("heading", { name: "Zmiana połączeń" })).toBeTruthy();
    expect(screen.getByText("Sieć: brak dostępu wychodzącego.")).toBeTruthy();
    await fill("Nazwa odwołania do sekretu (opcjonalnie)", "mail_ref");
    await fill("Odwołanie do sekretu (opcjonalnie)", "not-a-reference");
    expect(screen.getAllByText(/Pole sekretu przyjmuje tylko odwołanie/).length).toBeGreaterThan(0);
  });

  it("says in Polish that the settings were not read", async () => {
    serve(scenarioHost(undefined, { list_artifacts: () => new Refusal(500, "sfx.test.refused", "not now") }));
    open("/scenarios/inv/configure");
    expect((await screen.findAllByText("sfx.test.refused")).length).toBeGreaterThan(0);
    expect(screen.getByRole("heading", { name: "Konfiguracja" })).toBeTruthy();
  });
});
