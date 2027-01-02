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
const press = async (name: string | RegExp) => fireEvent.click(await screen.findByRole("button", { name }));

describe("Describe in Polish", () => {
  it("opens a scenario and says in Polish why it could not", async () => {
    const calls = serve({ open_scenario: () => new Refusal(409, "sfx.test.refused", "already open") });
    open("/new");
    await fill("Identyfikator scenariusza", "inv");
    await fill("Problem biznesowy", "Sort invoices");
    await fill("Co ma zostać osiągnięte", "Sorted");
    await fill("Obszar działalności", "finance");
    await fill("Identyfikator zadania", "wi-1");
    await press(/^Otwórz scenariusz/);
    expect(await screen.findByText("sfx.test.refused")).toBeTruthy();
    expect(calls.find((call) => call.operation === "open_scenario")?.body).toMatchObject({ language: "en" });
    expect(screen.getByRole("heading", { name: "Nowy scenariusz" })).toBeTruthy();
    expect(screen.getByRole("option", { name: "wewnętrzne" })).toBeTruthy();
  });

  it("shows the recorded problem and the documents", async () => {
    serve(scenarioHost(["problem-statement"]));
    open("/scenarios/inv/describe");
    expect(await screen.findByRole("heading", { name: "Zapisany problem" })).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Dokumenty" })).toBeTruthy();
    await press(/^Prześlij/);
    expect(screen.getAllByText("Wybierz plik.").length).toBeGreaterThan(0);
  });
});
