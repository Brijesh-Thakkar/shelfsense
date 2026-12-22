import js from "@eslint/js";
import { defineConfig, globalIgnores } from "eslint/config";
import reactHooks from "eslint-plugin-react-hooks";
import tseslint from "typescript-eslint";

const HTML_SINKS = "/^(dangerouslySetInnerHTML|innerHTML|outerHTML|srcdoc|srcDoc)$/";
const HTML_MESSAGE = "SEC-12: show user text as text only, never as HTML.";

// SEC-12. ESLint's own no-eval and no-new-func (below) cover code built from strings.
const bannedHtml = [
  `JSXAttribute[name.name=${HTML_SINKS}]`,
  `Property[key.name=${HTML_SINKS}]`,
  `Property[key.value=${HTML_SINKS}]`,
  `MemberExpression[property.name=${HTML_SINKS}]`,
  `MemberExpression[property.value=${HTML_SINKS}]`,
  "CallExpression[callee.property.name=/^(insertAdjacentHTML|setHTMLUnsafe)$/]",
  "CallExpression[callee.object.name='document'][callee.property.name=/^(write|writeln)$/]",
].map((selector) => ({ selector, message: HTML_MESSAGE }));

export default defineConfig(
  globalIgnores([
    "**/dist/",
    "**/.wrangler/",
    ".cache/",
    ".claude/",
    "**/.venv/",
    "**/worker-configuration.d.ts",
  ]),
  {
    files: ["**/*.{js,ts,tsx}"],
    extends: [js.configs.recommended, tseslint.configs.strictTypeChecked],
    // No comment in a source file can switch a security rule off.
    linterOptions: { noInlineConfig: true },
    languageOptions: {
      parserOptions: {
        projectService: true,
        tsconfigRootDir: import.meta.dirname,
      },
    },
    rules: {
      "no-eval": "error",
      "no-new-func": "error",
      "no-restricted-syntax": ["error", ...bannedHtml],
    },
  },
  {
    files: ["web/**/*.{ts,tsx}"],
    extends: [reactHooks.configs.flat.recommended],
  },
);
