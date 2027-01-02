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

describe("Understand in Polish", () => {
  it("shows the summary and says in Polish what is left to confirm", async () => {
    serve(scenarioHost(undefined, { store_specification: () => new Refusal(409, "sfx.test.refused", "not now") }));
    open("/scenarios/inv/understand");
    expect(await screen.findByRole("heading", { name: "Zanim przejdziesz dalej" })).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Decyzje automatyczne: bez udziału człowieka" })).toBeTruthy();
    await press("To się nie zgadza (Reguły 1)");
    await fill("Reguła", "Unknown supplier goes to a person");
    await press(/^Zapisz poprawkę/);
    expect(await screen.findByText("sfx.test.refused")).toBeTruthy();
  });

  it("asks for the interview first", async () => {
    serve(scenarioHost(["problem-statement"]));
    open("/scenarios/inv/understand");
    expect(await screen.findByRole("link", { name: "Najpierw trzeba przeprowadzić wywiad." })).toBeTruthy();
  });
});
