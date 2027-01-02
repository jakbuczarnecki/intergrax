import { describe, expect, it } from "vitest";
import { base64 } from "./files";

// jsdom has no File.arrayBuffer; browsers do.
function chosen(bytes: number[]) {
  const file = new File([], "a.bin");
  return Object.assign(file, { arrayBuffer: async () => new Uint8Array(bytes).buffer });
}

describe("base64 of a file", () => {
  it("encodes every byte, also the ones that are not text", async () => {
    await expect(base64(chosen([0, 255, 65]))).resolves.toBe("AP9B");
  });

  it("encodes an empty file as nothing", async () => {
    await expect(base64(chosen([]))).resolves.toBe("");
  });
});
