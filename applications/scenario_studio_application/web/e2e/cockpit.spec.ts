// The mission cockpit against a host (see setup.ts) that holds REF-1 with an active mission, a grant in force and one
// evaluated candidate. The tests pause the mission, withdraw the grant and stop the mission, so start the host again
// before a second run.
import { expect, test, type Page } from "@playwright/test";
import { requireHost, scenario, signedInAt } from "./setup";

requireHost();
test.describe.configure({ mode: "serial" });

const part = (page: Page, name: string) => page.getByRole("region", { name, exact: true });
/** The text of a chip starts with a hidden icon. */
const chip = (page: Page, region: string, label: string) =>
  part(page, region).locator("span").filter({ hasText: new RegExp(`${label}$`) }).first();

async function openCockpit(page: Page) {
  await signedInAt(page, `/scenarios/${scenario}/mission`);
  await expect(page.getByRole("table", { name: "How success is measured" })).toBeVisible();
}

/** Fills the reason of one control, asks and confirms. */
async function order(page: Page, name: string, confirm: string) {
  await part(page, name).getByLabel(/^Reason \(required\)/).fill("Checked by a person");
  await part(page, name).getByRole("button", { name }).click();
  await page.getByRole("dialog").getByRole("button", { name: confirm }).click();
}

test("the mission is reached from the scenario and shows only what the server holds", async ({ page }) => {
  await signedInAt(page, `/scenarios/${scenario}/test`);
  await page.getByRole("link", { name: "Mission", exact: true }).click();
  await expect(page.getByText("SANDBOX / NOT PRODUCTION")).toBeVisible();
  await expect(chip(page, "Mission state", "Active")).toBeVisible();
  await expect(chip(page, "Grant and limits", "In force")).toBeVisible();
  await expect(part(page, "Acceptance checklist").getByText(/the goal this mission is locked to/)).toBeVisible();
  await expect(part(page, "Iterations").getByText("Not recorded").first()).toBeVisible();
});

test("the page fits 320 pixels", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 800 });
  await openCockpit(page);
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(overflow).toBeLessThanOrEqual(0);
});

test("pause, and the refusal to resume", async ({ page }) => {
  await openCockpit(page);
  await order(page, "Pause the mission", "Yes, pause it");
  await expect(page.getByText(/The server answered: Paused/)).toBeVisible();
  await expect(chip(page, "Mission state", "Paused")).toBeVisible();

  await order(page, "Ask to resume the mission", "Send the request");
  await expect(part(page, "Ask to resume the mission").getByRole("alert")).toBeVisible();
  await expect(chip(page, "Mission state", "Paused")).toBeVisible();
});

test("the grant is withdrawn, then the mission is stopped", async ({ page }) => {
  await openCockpit(page);
  await order(page, "Withdraw the grant", "Yes, withdraw the grant");
  await expect(chip(page, "Grant and limits", "Withdrawn")).toBeVisible();

  await order(page, "Stop the mission", "Yes, stop it for good");
  await expect(chip(page, "Mission state", "Stopped for good")).toBeVisible();
});
