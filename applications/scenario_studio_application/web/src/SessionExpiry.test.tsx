import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { SessionProvider } from "./auth/session";

interface Sent {
  operation: string;
  token: string | null;
}

const sent: Sent[] = [];
let accepted = "";

function serve(operation: string, token: string | null): Response {
  if (token !== `Bearer ${accepted}`) {
    return Response.json({ "sfx.error": { code: "auth.token_expired", message: "The token expired." } }, { status: 401 });
  }
  if (operation === "open_scenario") {
    const record = { scenario_id: "REF-1" };
    return Response.json({ operation_id: operation, schema_id: "sfx.test.v1", canonical_digest: "", record });
  }
  return Response.json({ "sfx.error": { code: "sfx.test.none", message: "Nothing here." } }, { status: 404 });
}

function open(path: string) {
  render(
    <MemoryRouter initialEntries={[path]}>
      <SessionProvider>
        <App />
      </SessionProvider>
    </MemoryRouter>,
  );
  type("Access token", "first-token");
  type("Workspace ID", "ws-1");
  press("Sign in");
}

const field = (label: string) => screen.getByLabelText<HTMLInputElement>(label);
const type = (label: string, value: string) => fireEvent.change(field(label), { target: { value } });
const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }));
const tokensOf = (operation: string) => sent.filter((item) => item.operation === operation).map((item) => item.token);

function describeScenario() {
  type("Scenario ID", "REF-1");
  type("Work item ID", "WI-1");
  type("The business problem", "Invoices are matched by hand.");
  type("What should be achieved", "Match them in a minute.");
  type("Business area", "finance");
}

beforeEach(() => {
  sent.length = 0;
  accepted = "first-token";
  vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
    const operation = (url.split("?")[0] ?? "").replace("/v1/sfx/", "");
    const token = new Headers(init.headers).get("authorization");
    sent.push({ operation, token });
    return serve(operation, token);
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("a session that ends while the person works", () => {
  it("keeps what was typed, sends nothing by itself and saves it under the new token", async () => {
    open("/new");
    describeScenario();
    accepted = "second-token";
    press("Open the scenario");
    await screen.findByRole("heading", { name: "Sign in again" });
    expect(field("The business problem").value).toBe("Invoices are matched by hand.");

    type("Access token", "second-token");
    press("Continue");

    await waitFor(() => expect(screen.queryByRole("heading", { name: "Sign in again" })).toBeNull());
    expect(field("The business problem").value).toBe("Invoices are matched by hand.");
    expect(tokensOf("open_scenario")).toEqual(["Bearer first-token"]);

    press("Open the scenario");
    await waitFor(() => expect(tokensOf("open_scenario")).toEqual(["Bearer first-token", "Bearer second-token"]));
    await waitFor(() => expect(screen.queryByLabelText("Scenario ID")).toBeNull());
  });

  it("asks again when the new token is refused too", async () => {
    open("/new");
    describeScenario();
    accepted = "third-token";
    press("Open the scenario");
    await screen.findByRole("heading", { name: "Sign in again" });
    type("Access token", "second-token");
    press("Continue");
    await waitFor(() => expect(screen.queryByRole("heading", { name: "Sign in again" })).toBeNull());

    press("Open the scenario");

    await screen.findByRole("heading", { name: "Sign in again" });
    expect(field("The business problem").value).toBe("Invoices are matched by hand.");
  });

  it("reads again what the old token was refused for", async () => {
    accepted = "second-token";
    open("/");
    await screen.findByRole("heading", { name: "Sign in again" });
    await screen.findAllByText("The token expired.", { exact: false });

    type("Access token", "second-token");
    press("Continue");

    await waitFor(() => expect(screen.queryByText("The token expired.", { exact: false })).toBeNull());
    expect(tokensOf("list_scenarios")).toContain("Bearer second-token");
  });

  it("drops what was typed when the person signs out instead", async () => {
    vi.stubGlobal("confirm", () => true);
    open("/new");
    describeScenario();
    accepted = "second-token";
    press("Open the scenario");
    await screen.findByRole("heading", { name: "Sign in again" });

    press("Sign out");
    type("Access token", "second-token");
    press("Sign in");

    expect(field("The business problem").value).toBe("");
  });
});
