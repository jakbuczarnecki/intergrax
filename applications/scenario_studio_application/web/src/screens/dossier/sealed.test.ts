import { expect, it } from "vitest";
import { seal } from "./sealed";

it("seals a request with the digest the server computes", async () => {
  // Vector computed with agents/scenario_factory canonical_digest.
  const sealed = await seal({ b: null, a: "zażółć \"x\"\n", c: [1, { e: true, d: "€" }] });

  expect(sealed.canonical_digest).toBe("sha256:32b1871586c336a8942fba577c915007cf47518f050596ec711c2b4c2d14d10b");
});
