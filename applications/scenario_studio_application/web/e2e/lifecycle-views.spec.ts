// Build to Improve, dossier, timeline and catalog against a locally started host that holds REF-1.
// Needs SFX_E2E_TOKEN and SFX_E2E_WORKSPACE; the preview server forwards /v1 to SFX_STUDIO_DEV_HOST.
import { expect, test, type Page } from "@playwright/test";

const token = process.env["SFX_E2E_TOKEN"];
const workspace = process.env["SFX_E2E_WORKSPACE"];

test.skip(!token || !workspace, "needs a running host: set SFX_E2E_TOKEN and SFX_E2E_WORKSPACE");

async function signedInAt(page: Page, path: string) {
  await page.goto(path);
  await page.getByLabel("Access token").fill(token ?? "");
  await page.getByLabel("Workspace ID").fill(workspace ?? "");
  await page.getByRole("button", { name: "Sign in" }).click();
}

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
    await signedInAt(page, `/scenarios/REF-1/${path}`);

    await expect(page.getByRole("heading", { level: 1, name: heading })).toBeVisible();
    await expect(page.getByText("Sandbox only").first()).toBeVisible();
    await expect(page.getByText("Loading")).toHaveCount(0);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);
  });
}

test("the catalog says that it holds metadata only", async ({ page }) => {
  await signedInAt(page, "/catalog");

  await expect(page.getByText(/Metadata only/)).toBeVisible();
});
