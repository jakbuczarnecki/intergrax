import { screen, waitFor } from "@testing-library/react";
import { useEffect } from "react";
import { describe, expect, it } from "vitest";
import { click, installDom, refuse, renderSignedIn, type } from "../screens/testHarness";
import { useSession } from "./session";
import { SignInAgain } from "./SignInAgain";

installDom();

const token = (sub: string, salt = "") =>
  `h.${btoa(JSON.stringify({ iss: "idp", sub, salt })).replaceAll("+", "-").replaceAll("/", "_").replaceAll("=", "")}.s`;

/** Signs in with the first token and lets the service refuse it. */
function Expired({ first }: { first: string }) {
  const { client, signIn } = useSession();
  useEffect(() => signIn(first, "ws-1"), [first, signIn]);
  return (
    <button type="button" onClick={() => void client.call("list_scenarios", {} as never).catch(() => undefined)}>
      Read
    </button>
  );
}

async function expire(first: string) {
  renderSignedIn(
    <>
      <SignInAgain />
      <Expired first={first} />
    </>,
    { list_scenarios: () => refuse("auth.token_expired", "The token expired.", 401) },
  );
  click("Read");
  await screen.findByRole("heading", { name: "Sign in again" });
}

const give = (value: string) => {
  type("Access token", value);
  click("Continue");
};

describe("signing in again", () => {
  it("refuses a token that names another person or nobody, and takes one of the same person", async () => {
    await expire(token("anna"));

    give(token("piotr"));
    await screen.findByText(/does not name the person who was signed in/);
    give("unreadable");
    expect(screen.getByRole("heading", { name: "Sign in again" })).toBeTruthy();

    give(token("anna", "new"));
    await waitFor(() => expect(screen.queryByRole("heading", { name: "Sign in again" })).toBeNull());
  });

  it("takes any token after one that names nobody: only the service can tell them apart", async () => {
    await expire("opaque-1");
    give("opaque-2");
    await waitFor(() => expect(screen.queryByRole("heading", { name: "Sign in again" })).toBeNull());
  });
});
