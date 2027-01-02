// A new scenario walked in the browser from the description to the certification and the dossier, against the seeded
// host (see setup.ts). One person writes, another approves and certifies. The host's sandbox and run evidence are
// test doubles, so the walk proves the screens and the service rules, never a run.
import { expect, test, type Page } from "@playwright/test";
import { authorSignedInAt, requireHost, signedInAt } from "./setup";

requireHost();
test.use({ actionTimeout: 15_000 });

const press = (page: Page, name: string) => page.getByRole("button", { name }).click();
const said = (page: Page, text: RegExp | string) => expect(page.getByText(text).first()).toBeVisible();
/** A link of the step navigation: the token lives in memory, so a reload would sign the person out. */
const step = (page: Page, name: string) => page.getByRole("link", { name, exact: true }).click();

test("a new scenario goes from the description to the certification and the dossier", async ({ page }) => {
  test.setTimeout(300_000);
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
    // The customer has other scenarios, so a person declares the links of the summary version shown first.
    await expect(page.getByRole("region", { name: "Links with other scenarios" })).toBeVisible();
    await press(page, "State that there are no links for summary version");
    await said(page, /The links of summary version \d+ were declared/);
    await press(page, "Publish the design version");
    await said(page, /Design version 1 is published/);
  });

  await test.step("configure", async () => {
    await step(page, "Configure");
    await page.getByLabel("Connect to").selectOption({ index: 1 });
    await page.getByLabel("Adapter name").fill("erp.adapter");
    await press(page, "Save connections");
    // The whole sentence: the page says "saved" before the save too, and leaving early would lose it.
    await said(page, "The connection settings were saved.");
  });

  await test.step("approve", async () => {
    await signedInAt(page, `/approvals/${id}/v/1`);
    await page.getByLabel("Reason (required)").fill("The design matches the stated goal.");
    await press(page, "Approve this version");
    await press(page, "Confirm approval");
    await said(page, "Version 1 is approved for the sandbox.");
  });

  let casesFile = "";

  await test.step("test plan and mission", async () => {
    // The author goes on: whoever builds cannot certify, so the approver stays out of the work until then.
    await authorSignedInAt(page, "/");
    await page.getByRole("row").filter({ hasText: id }).getByRole("link", { name: /^Resume / }).click();
    await page.getByRole("link", { name: "Open Test" }).click();
    const plan = page.getByRole("region", { name: "Acceptance cases" });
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
    const download = page.waitForEvent("download");
    await press(page, "Save the acceptance cases as a file");
    casesFile = await (await download).path();
    await page.getByLabel("How the work is led").selectOption("MANUAL");
    await press(page, "Lock the mission");
    await page.getByRole("dialog").getByRole("checkbox").check();
    await press(page, "Lock goal and cases");
    await said(page, /The mission is locked/);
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

  await test.step("iteration and evaluation", async () => {
    await press(page, "Record the iteration");
    await said(page, "The iteration is recorded.");
    await page.getByLabel("Sandbox run").selectOption({ index: 1 });
    const chooser = page.getByRole("group", { name: "Which run" });
    await chooser.getByLabel("Mission", { exact: true }).selectOption({ index: 1 });
    await chooser.getByLabel("Candidate", { exact: true }).selectOption({ index: 1 });
    // The saved file, not the memory of the page, is what a person has on another day.
    await page.getByLabel("File of the acceptance cases").setInputFiles(casesFile);
    await press(page, "Evaluate this run");
    await said(page, "The run is evaluated.");
  });

  await test.step("run", async () => {
    await step(page, "Run");
    await press(page, "Make and show the run report");
    await said(page, "Run report recorded and shown below.");
  });

  await test.step("present", async () => {
    await step(page, "Present");
    // An estimate needs every number with its source.
    await expect(page.getByLabel("Currency")).toBeVisible();
    for (const number of await page.getByRole("group").filter({ has: page.getByLabel("Where it comes from") }).all()) {
      await number.getByLabel("Number").fill("12");
      await number.getByLabel("How it is known").selectOption("ESTIMATED");
      await number.getByLabel("Where it comes from").fill("note-1");
    }
    await page.getByLabel("Currency").fill("EUR");
    await press(page, "Record the value estimate");
    await said(page, "Value report recorded and shown below.");
  });

  const dossier = `/scenarios/${id}/dossier`;
  const chooseRun = () => page.getByLabel("Sandbox run").selectOption({ index: 1 });

  await test.step("qualification", async () => {
    await page.getByRole("link", { name: "Qualification and dossier" }).click();
    await chooseRun();
    await page.getByLabel("Test plan", { exact: true }).selectOption("PASS");
    await page.getByLabel("Verdict").selectOption("PASS");
    await press(page, "Record the qualification");
    await said(page, "The qualification is recorded.");
  });

  await test.step("certification by the second person", async () => {
    await signedInAt(page, dossier);
    await press(page, "Certify in the sandbox");
    await page.getByRole("dialog").getByRole("checkbox").check();
    await press(page, "Certify version 1");
    await said(page, "The sandbox qualification is certified.");
  });

  await test.step("dossier", async () => {
    await chooseRun();
    await press(page, "Assemble");
    await said(page, "The dossier is assembled.");
  });

  await test.step("path", async () => {
    await step(page, "Path");
    const row = (name: string) => page.getByRole("row").filter({ has: page.getByRole("cell", { name, exact: true }) });
    for (const done of ["Describe", "Design", "Approve", "Build", "Run", "Present"]) {
      await expect(row(done).getByText("Done", { exact: true })).toBeVisible();
    }
    await expect(row("Links to other scenarios").getByText("Done", { exact: true })).toBeVisible();
    await expect(row("Proposal").getByText("Waiting", { exact: true })).toBeVisible();
    await expect(row("Realized value").getByText("Not reached", { exact: true })).toBeVisible();
    await row("Proposal").getByRole("link", { name: /^Open / }).click();
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  });

  await test.step("improve", async () => {
    // Last: a new version supersedes the specification the certification and the dossier rest on.
    await authorSignedInAt(page, `/scenarios/${id}/improve`);
    const rule = page.getByLabel(/^Rule /).first();
    await rule.fill(`${await rule.inputValue()} (improved)`);
    await press(page, "Preview before saving");
    await press(page, "Save as a new version");
    await said(page, /Saved as summary version \d+\./);
  });
});
