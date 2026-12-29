import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { afterEach, describe, expect, it } from "vitest";
import { App } from "./App";
import { SessionProvider } from "./auth/session";

afterEach(cleanup);

function open(path: string) {
  render(
    <MemoryRouter initialEntries={[path]}>
      <SessionProvider>
        <App />
      </SessionProvider>
    </MemoryRouter>,
  );
}

function signIn() {
  fireEvent.change(screen.getByLabelText("Access token"), { target: { value: "unit-token" } });
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
}

describe("application shell", () => {
  it("shows no scenario content before sign-in", () => {
    open("/scenarios/REF-1/design");

    expect(screen.getByRole("heading", { name: "Sign in" })).toBeTruthy();
    expect(screen.queryByRole("navigation", { name: "Lifecycle steps" })).toBeNull();
  });

  it("shows eleven steps, the state chip and no invented data", () => {
    open("/scenarios/REF-1/design/v/2");
    signIn();

    expect(screen.getByRole("heading", { name: "Design is not built yet" })).toBeTruthy();
    expect(screen.getByRole("navigation", { name: "Lifecycle steps" }).querySelectorAll("li")).toHaveLength(11);
    expect(screen.getByText("State: not loaded")).toBeTruthy();
    expect(screen.getByText("The link names version 2.")).toBeTruthy();
  });

  it("stores the token nowhere", () => {
    open("/");
    signIn();

    expect(window.localStorage.length + window.sessionStorage.length).toBe(0);
    expect(document.body.innerHTML).not.toContain("unit-token");
  });

  it("does not know an unknown step", () => {
    open("/scenarios/REF-1/deploy");
    signIn();

    expect(screen.getByRole("heading", { name: "Page not found" })).toBeTruthy();
  });
});
