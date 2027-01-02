import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LanguageProvider } from "../../language/context";
import { installDom } from "../testHarness";
import { ScreenIntro } from "./ScreenIntro";

installDom();

describe("ScreenIntro", () => {
  it("says which question is answered and who acts next", () => {
    render(
      <LanguageProvider>
        <ScreenIntro question="What was lost?" next="The owner of the process." />
      </LanguageProvider>,
    );

    expect(screen.getByText("What was lost?")).toBeTruthy();
    expect(screen.getByText("The owner of the process.")).toBeTruthy();
    expect(screen.getByText("This screen answers:")).toBeTruthy();
    expect(screen.getByText("Who acts next:")).toBeTruthy();
  });
});
