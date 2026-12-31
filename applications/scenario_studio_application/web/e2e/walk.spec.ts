// A new scenario walked through the eleven steps in the browser, against the seeded host (see setup.ts). One person
// writes, another approves. The walk stops short at two steps, and asserts that the screens say so: Run (step 9) and
// Present (step 10) need a mission and a candidate, which have no form in Studio (an IDE over MCP or the API records
// them), and their reports need platform run evidence, which this offline host does not compose.
import { expect, test, type Page } from "@playwright/test";
import { authorSignedInAt, requireHost, signedInAt } from "./setup";

requireHost();
test.use({ actionTimeout: 15_000 });

const press = (page: Page, name: string) => page.getByRole("button", { name }).click();
const said = (page: Page, text: RegExp | string) => expect(page.getByText(text).first()).toBeVisible();
/** A link of the step navigation: the token lives in memory, so a reload would sign the person out. */
const step = (page: Page, name: string) => page.getByRole("link", { name, exact: true }).click();

test("a new scenario goes from the description to an improved version", async ({ page }) => {
  test.setTimeout(180_000);
  const id = `walk-${Date.now()}`;

  await test.step("describe", async () => {
    await authorSignedInAt(page, "/new");
    await page.getByLabel("Scenario ID").fill(id);
    await page.getByLabel("Work item ID").fill(`wi-${id}`);
    await page.getByLabel("The business problem").fill("Invented: supplier invoices are checked by hand.");
    await page.getByLabel("What should be achieved").fill("Every invented invoice is checked.");
    await page.getByLabel("Business area").fill("finance");
    await press(page, "Open the scenario");
    await said(page, "The scenario was opened.");
  });

  await test.step("discover", async () => {
    await page.getByRole("link", { name: "Go to the interview" }).click();
    await press(page, "Start the interview");
    const answer = page.getByLabel("Your answer");
    const done = page.getByRole("link", { name: "Check what was understood" });
    for (let turn = 1; turn <= 30; turn += 1) {
      await expect(answer.or(done)).toBeVisible();
      if (await done.isVisible()) {
        break;
      }
      const question = await page.getByRole("heading", { level: 2 }).first().textContent();
      await answer.fill(`Invented answer ${turn}`);
      await press(page, "Store answer");
      await expect(page.getByRole("heading", { level: 2, name: question ?? "", exact: true })).toHaveCount(0);
    }
    await done.click();
  });

  await test.step("understand", async () => {
    await page.getByLabel("Short technical name").fill("invoice_walk");
    await press(page, "Write the summary");
    // Only a level L2 design runs in the sandbox.
    await press(page, "Edit level of action requested");
    await page.getByRole("form", { name: "Edit Level of action requested" }).getByLabel("Level").selectOption("L2");
    await press(page, "Save correction");
    await said(page, /saved as a new version|Saved as version/i);
  });

  await test.step("design", async () => {
    await step(page, "Design");
    const rule = page.getByRole("group", { name: "Invented answer" }).first();
    await rule.getByLabel(/^How is it met/).selectOption("REUSE_AS_IS");
    await rule.getByLabel(/^Kind of part/).selectOption("tool");
    await rule.getByLabel(/^Name of the part/).fill("rules.vat_check");
    await press(page, "Add an agent");
    await page.getByLabel("Agent 1: ID").fill("matcher");
    await page.getByLabel("Agent 1: what it does").fill("matches");
    await press(page, "Publish the design version");
    await said(page, /Design version 1 is published/);
  });

  await test.step("configure", async () => {
    await step(page, "Configure");
    await page.getByLabel("Connect to").selectOption({ index: 1 });
    await page.getByLabel("Adapter name").fill("erp.adapter");
    await press(page, "Save connections");
    await said(page, /saved/i);
  });

  await test.step("approve", async () => {
    await signedInAt(page, `/approvals/${id}/v/1`);
    await page.getByLabel("Reason (required)").fill("The design matches the stated goal.");
    await press(page, "Approve this version");
    await press(page, "Confirm approval");
    await said(page, "Version 1 is approved for the sandbox.");
  });

  await test.step("test plan", async () => {
    await page.getByRole("link", { name: "Scenarios" }).click();
    await page.getByRole("row").filter({ hasText: id }).getByRole("link", { name: /^Resume / }).click();
    await page.getByRole("link", { name: "Open Test" }).click();
    const plan = page.getByRole("region", { name: "Make the test plan" });
    await expect(plan).toBeVisible();
    for (const kind of await plan.getByLabel("Main case: kind of case").all()) {
      await kind.selectOption("NEGATIVE");
    }
    for (const field of await plan.getByLabel("Main case: what happens").all()) {
      await field.fill("An invented invoice without a number");
    }
    for (const field of await plan.getByLabel("Main case: what must come out").all()) {
      await field.fill("ACCEPTED");
    }
    await press(page, "Make the test plan");
    await said(page, /Test plan version 1/);
  });

  await test.step("build", async () => {
    await step(page, "Build");
    await press(page, "Submit for building");
    await press(page, "Run this job");
    await said(page, "The job is now: Finished.");
    await press(page, "Run security checks");
    await said(page, "Security checks recorded.");
  });

  await test.step("test", async () => {
    await step(page, "Test");
    await press(page, "Run sandbox tests");
    await said(page, "Sandbox run recorded. Read its results below.");
  });

  await test.step("run", async () => {
    await step(page, "Run");
    await page.getByLabel("Sandbox run").selectOption({ index: 1 });
    await said(page, /No mission is recorded for this scenario/);
    await expect(page.getByRole("button", { name: "Make and show the run report" })).toBeDisabled();
  });

  await test.step("present", async () => {
    await step(page, "Present");
    await said(page, /No mission is recorded for this scenario/);
    await expect(page.getByRole("button", { name: "Record the value estimate" })).toBeDisabled();
  });

  await test.step("improve", async () => {
    await step(page, "Improve");
    const rule = page.getByLabel(/^Rule /).first();
    await rule.fill(`${await rule.inputValue()} (improved)`);
    await press(page, "Preview before saving");
    await press(page, "Save as a new version");
    await said(page, /Saved as specification version \d+\./);
  });
});
