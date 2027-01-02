import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { LanguageProvider } from "../../language/context";
import type { Action } from "./hooks";
import { ActionFeedback } from "./parts";

afterEach(cleanup);

const action = (state: Partial<Action>): Action => ({
  busy: false,
  error: undefined,
  message: undefined,
  blocked: undefined,
  run: () => {},
  ...state,
});

const show = (state: Partial<Action>) => (
  <LanguageProvider>
    <ActionFeedback action={action(state)} />
  </LanguageProvider>
);

describe("ActionFeedback", () => {
  it.each([{ message: "Recorded." }, { blocked: "Not allowed yet." }])("moves the focus to the result %o", (state) => {
    const view = render(show({}));
    expect(document.activeElement).toBe(document.body);
    view.rerender(show(state));
    const said = screen.getByText(Object.values(state)[0] as string);
    expect(document.activeElement?.contains(said)).toBe(true);
    expect(document.activeElement).not.toBe(document.body);
  });
});
