// Rules without a part, a corrected rule, a rejection and a run from the list, against a host (see setup.ts) that holds
// REF-1 with one recorded sandbox run and a newer design that waits for a decision and leaves one rule unbound.
// The last test decides about that design, so start the host again before a second run.
import { expect, test, type Page } from "@playwright/test";
import { requireHost, scenario, signedInAt } from "./setup";

requireHost();
test.describe.configure({ mode: "serial" });

async function openWaitingPackage(page: Page) {
  await signedInAt(page, "/approvals");
  await page.locator(`a[href^="/approvals/${scenario}/v/"]`).first().click();
  await expect(page.getByRole("region", { name: "Your decision" })).toBeVisible();
}

test("a rule that nothing carries out is named in words before the decision", async ({ page }) => {
  await openWaitingPackage(page);
  const first = page.getByRole("region", { name: "Read this first" });
  await expect(first.getByText(/nothing carries out this rule yet/).first()).toBeVisible();

  const [gap, decision] = await Promise.all([
    first.boundingBox(),
    page.getByRole("region", { name: "Your decision" }).boundingBox(),
  ]);
  expect(gap?.y ?? Infinity).toBeLessThan(decision?.y ?? 0);

  await page.getByLabel("Reason (required)").fill("Read, not decided.");
  await expect(page.getByRole("button", { name: "Approve this version" })).toBeEnabled();
});

test("a run is chosen from the list, without a typed ID", async ({ page }) => {
  await signedInAt(page, `/scenarios/${scenario}/test`);
  await page.getByLabel("Sandbox run").selectOption({ index: 1 });
  await expect(page.getByRole("region", { name: "Rules in this run" }).getByRole("table")).toBeVisible();

  await page.getByRole("button", { name: "Read the business result" }).click();
  await expect(page.getByText("Evaluation record read.")).toBeVisible();
  await expect(page.getByText(/Business result: /).first()).toBeVisible();
});

test("one rule is corrected as a new version", async ({ page }) => {
  await signedInAt(page, `/scenarios/${scenario}/improve`);
  const rule = page.getByLabel(/^Rule /).first();
  await rule.fill(`${await rule.inputValue()} (corrected)`);
  await page.getByRole("button", { name: "Preview before saving" }).click();
  await expect(page.getByRole("region", { name: "Preview, nothing is stored" })).toBeVisible();

  await page.getByRole("button", { name: "Save as a new version" }).click();
  await expect(page.getByText(/Saved as specification version \d+\./)).toBeInViewport();
  await expect(rule).toHaveValue(/\(corrected\)$/);
});

test("a design is rejected with a reason", async ({ page }) => {
  await openWaitingPackage(page);
  await page.getByLabel("Reason (required)").fill("One rule has no part that carries it out.");
  await page.getByRole("button", { name: "Reject this version" }).click();
  const confirm = page.getByRole("group", { name: "Confirm your decision" });
  await expect(confirm).toContainText("One rule has no part that carries it out.");
  await confirm.getByRole("button", { name: "Confirm rejection" }).click();
  await expect(page.getByText(/is rejected\. The rejection is final for this version\./)).toBeVisible();

  await signedInAt(page, "/approvals");
  await expect(page.getByText("Reason: One rule has no part that carries it out.")).toBeVisible();
});
