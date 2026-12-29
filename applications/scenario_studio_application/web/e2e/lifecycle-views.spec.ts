// Build to Improve, dossier, timeline, approval inbox and catalog against a host that holds REF-1 (see setup.ts).
import { expect, test } from "@playwright/test";
import { requireHost, scenario, signedInAt } from "./setup";

requireHost();

const VIEWS = [
  ["build", "Build"],
  ["test", "Sandbox tests"],
  ["run", "Run results"],
  ["present", "Report and value"],
  ["improve", "Improve and versions"],
  ["dossier", "Qualification and dossier"],
  ["timeline", "Timeline"],
] as const;

for (const [path, heading] of VIEWS) {
  test(`${heading} is labelled sandbox only and fits 320 px`, async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 800 });
    await signedInAt(page, `/scenarios/${scenario}/${path}`);

    await expect(page.getByRole("heading", { level: 1, name: heading })).toBeVisible();
    await expect(page.getByText("Sandbox only").first()).toBeVisible();
    await expect(page.getByText(/^Loading/)).toHaveCount(0);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);
  });
}

test("the catalog says that it holds metadata only", async ({ page }) => {
  await signedInAt(page, "/catalog");

  await expect(page.getByText(/Metadata only/)).toBeVisible();
});

test("the approval inbox lists what waits and what was decided", async ({ page }) => {
  await signedInAt(page, "/approvals");

  await expect(page.getByRole("heading", { level: 2, name: "Waiting for a decision" })).toBeVisible();
  await expect(page.getByRole("heading", { level: 2, name: "Decided" })).toBeVisible();
});
