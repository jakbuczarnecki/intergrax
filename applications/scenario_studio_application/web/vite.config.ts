import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// Development only: the API and MCP are served by the host, the build is served by the host itself.
const host = process.env["SFX_STUDIO_DEV_HOST"] ?? "http://127.0.0.1:8097";

export default defineConfig({
  plugins: [react()],
  server: { host: "127.0.0.1", proxy: { "/v1": host, "/mcp": host } },
  // No data: URLs, the host's Content-Security-Policy admits same-origin files only.
  build: { outDir: "dist", assetsInlineLimit: 0 },
  test: {
    environment: "jsdom",
    include: ["src/**/*.test.{ts,tsx}", "scripts/**/*.test.mjs"],
    // Whole screens are rendered; on a loaded machine the default 5 s is not enough.
    testTimeout: 20_000,
  },
});
