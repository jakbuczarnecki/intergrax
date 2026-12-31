// One setup for the specs that need a running Studio host. Start the host yourself, then set:
// SFX_STUDIO_DEV_HOST (its address; the preview server forwards /v1 there, see vite.config.ts),
// SFX_E2E_TOKEN and SFX_E2E_WORKSPACE, plus SFX_E2E_AUTHOR_TOKEN for the second person of the walk.
// SFX_E2E_SCENARIO names the scenario that holds REF-1 when its ID is another one.
// Use invented data only.
import { test, type Page } from "@playwright/test";

const token = process.env["SFX_E2E_TOKEN"];
const authorToken = process.env["SFX_E2E_AUTHOR_TOKEN"];
const workspace = process.env["SFX_E2E_WORKSPACE"];
export const scenario = process.env["SFX_E2E_SCENARIO"] ?? "REF-1";

export function requireHost() {
  const missing = !token || !workspace || !authorToken;
  const why = "needs a running Studio host: set SFX_E2E_TOKEN, SFX_E2E_AUTHOR_TOKEN and SFX_E2E_WORKSPACE";
  // In CI the host is part of the job, so a missing variable is a failure and never a quiet skip.
  if (missing && process.env["CI"]) {
    throw new Error(why);
  }
  test.skip(missing, why);
}

export async function signIn(page: Page, as = token) {
  await page.getByLabel("Access token").fill(as ?? "");
  await page.getByLabel("Workspace ID").fill(workspace ?? "");
  await page.getByRole("button", { name: "Sign in" }).click();
}

export async function signedInAt(page: Page, path: string) {
  await page.goto(path);
  await signIn(page);
}

/** The person who writes; the approvals need another one. */
export async function authorSignedInAt(page: Page, path: string) {
  await page.goto(path);
  await signIn(page, authorToken);
}
