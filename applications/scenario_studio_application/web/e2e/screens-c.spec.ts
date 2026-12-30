// SCR-01 to SCR-06 and SCR-14 against a locally started Studio host (see setup.ts).
import { expect, test } from "@playwright/test";
import { requireHost, signIn } from "./setup";

requireHost();

test("open a scenario, start the interview and find it again in the list", async ({ page }) => {
  const id = `e2e-${Date.now()}`;
  await page.goto("/new");
  await signIn(page);
  await page.getByLabel("Scenario ID").fill(id);
  await page.getByLabel("Work item ID").fill(`wi-${id}`);
  await page.getByLabel("The business problem").fill("Invented: supplier invoices arrive and are matched with orders.");
  await page.getByLabel("What should be achieved").fill("Invented invoices are matched.");
  await page.getByLabel("Business area").fill("finance");
  await page.getByRole("button", { name: "Open the scenario" }).click();
  await expect(page.getByText("The scenario was opened.")).toBeVisible();

  await page.getByRole("link", { name: "Go to the interview" }).click();
  await page.getByRole("button", { name: "Start the interview" }).click();
  await expect(page.getByText("The interview started.")).toBeInViewport();

  await page.getByRole("link", { name: "Scenarios" }).click();
  // The list shows the title; the ID is a detail of the same row.
  await expect(page.getByRole("row").filter({ hasText: id }).getByRole("link", { name: /^Resume / })).toBeVisible();
});

test("the screens fit a 320 px window without sideways scrolling", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 800 });
  await page.goto("/new");
  await signIn(page);
  await expect(page.getByRole("button", { name: "Open the scenario" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);

  await page.getByRole("link", { name: "Scenarios" }).click();
  await expect(page.getByRole("link", { name: /^Resume / }).first()).toBeAttached();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);
});
