import js from "@eslint/js";
import reactHooks from "eslint-plugin-react-hooks";
import tseslint from "typescript-eslint";

export default tseslint.config(
  { ignores: ["dist/", "test-results/", "playwright-report/", "src/api/schema.gen.ts"] },
  js.configs.recommended,
  ...tseslint.configs.strict,
  {
    files: ["**/*.{ts,tsx}"],
    plugins: { "react-hooks": reactHooks },
    rules: {
      ...reactHooks.configs.recommended.rules,
      // The token stays in memory (ADR-SFX-003): no browser storage at all.
      "no-restricted-globals": ["error", "localStorage", "sessionStorage", "indexedDB"],
      "no-console": "error",
    },
  },
  {
    // Screens compose the shared components; raw controls and inline styles belong in src/components.
    files: ["src/screens/**/*.{ts,tsx}"],
    rules: {
      "no-restricted-syntax": [
        "error",
        {
          selector: "JSXOpeningElement[name.name=/^(input|select|textarea|label|details|dl)$/]",
          message: "Use a component of src/components instead of a raw element.",
        },
        { selector: "JSXAttribute[name.name='style']", message: "No inline style in screens; use a class." },
      ],
    },
  },
  {
    files: ["scripts/**/*.mjs"],
    languageOptions: { globals: { process: "readonly", console: "readonly", URL: "readonly" } },
  },
);
