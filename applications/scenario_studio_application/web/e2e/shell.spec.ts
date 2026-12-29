import { expect, test } from "@playwright/test";

test("a deep link asks for a token, keeps the address and states what is not built", async ({ page }) => {
  await page.goto("/scenarios/REF-1/blueprint/v/2");
  await page.getByLabel("Access token").fill("e2e-token");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page).toHaveURL(/\/scenarios\/REF-1\/blueprint\/v\/2$/);
  await expect(page.getByRole("heading", { name: "Design is not built yet" })).toBeVisible();
  expect(await page.evaluate(() => window.localStorage.length + window.sessionStorage.length)).toBe(0);
});

test("the keyboard reaches the skip link first", async ({ page }) => {
  await page.goto("/");
  await page.keyboard.press("Tab");
  await expect(page.getByRole("link", { name: "Skip to main content" })).toBeFocused();
});
