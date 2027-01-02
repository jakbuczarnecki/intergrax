import js from "@eslint/js";
import reactHooks from "eslint-plugin-react-hooks";
import tseslint from "typescript-eslint";

/** Test files are exempt: they may put a screen into the whole application. */
const layer = (files, ignores, regex, message) => ({
  files: files.map((path) => `${path}/*.{ts,tsx}`),
  ignores: [...ignores, "**/*.test.{ts,tsx}"],
  rules: { "no-restricted-imports": ["error", { patterns: [{ regex, message }] }] },
});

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
          selector: "JSXOpeningElement[name.name=/^(button|input|select|textarea|label|table|dialog|details|dl)$/]",
          message: "Use a component of src/components instead of a raw element.",
        },
        { selector: "JSXAttribute[name.name='style']", message: "No inline style in screens; use a class." },
      ],
    },
  },
  // Layers: shell -> screens -> screens/shared -> components -> language and api. A layer never imports a higher one,
  // and a screen never imports another screen: what two screens need lives in screens/shared.
  layer(["src/api/**"], [], "^\\.\\./", "The API layer imports no other layer."),
  layer(["src/language"], [], "^\\.\\./", "The language layer imports no other layer."),
  layer(["src/language/catalog"], [], "^\\.\\./\\.\\./", "A catalog imports no other layer."),
  layer(["src/components/**"], [], "^\\.\\./(?!api/errors$|language/)", "A component knows no screen, session or operation."),
  layer(["src/auth/**"], [], "^\\.\\./(?!api/|components/|language/)", "Sign-in knows no screen."),
  layer(
    ["src/screens/shared/**"],
    ["src/screens/shared/testing/**"],
    "^(\\.\\./(?!\\.\\./)|\\.\\./\\.\\./(?!api/|auth/|components/|language/))",
    "A shared part knows no screen and no shell.",
  ),
  layer(
    ["src/screens/*/**"],
    ["src/screens/shared/**"],
    "^(\\.\\./(?!\\.\\./|shared/)|\\.\\./\\.\\./(?!api/|auth/|components/|language/))",
    "A screen knows no other screen and no shell; move what both need to screens/shared.",
  ),
  layer(
    ["src/screens"],
    [],
    "^(\\./(?!shared/)[^/]+/|\\.\\./(?!api/|auth/|components/|language/))",
    "A file of all screens knows no single screen and no shell.",
  ),
  {
    files: ["scripts/**/*.mjs"],
    languageOptions: { globals: { process: "readonly", console: "readonly", URL: "readonly" } },
  },
);
