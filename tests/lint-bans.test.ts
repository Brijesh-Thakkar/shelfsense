// SEC-12: prove that each banned pattern makes the real ESLint config fail.
import { ESLint } from "eslint";
import { beforeAll, describe, expect, test } from "vitest";

const eslint = new ESLint({ cwd: `${import.meta.dirname}/..` });

// Type-aware rules need a file that a tsconfig includes, so borrow the path of a real one.
const FILES = ["web/src/App.tsx", "edge/src/index.ts"];

async function errorRules(code: string, filePath: string): Promise<(string | null)[]> {
  const results = await eslint.lintText(code, { filePath });
  return results
    .flatMap((result) => result.messages)
    .filter((message) => message.severity === 2)
    .map((message) => message.ruleId);
}

const HTML = "no-restricted-syntax";

const BANNED: [name: string, rule: string, code: string][] = [
  ["innerHTML", HTML, `export const f = (el: { innerHTML: string }) => { el.innerHTML = "x"; };`],
  ["innerHTML by key", HTML, `export const f = (el: { innerHTML: string }) => { el["innerHTML"] = "x"; };`],
  ["innerHTML by object", HTML, `export const f = (el: object) => Object.assign(el, { innerHTML: "x" });`],
  ["dangerouslySetInnerHTML by object", HTML, `export const p = { dangerouslySetInnerHTML: { __html: "x" } };`],
  ["eval", "no-eval", `eval("1");`],
  ["globalThis.eval", "no-eval", `globalThis.eval("1");`],
  ["new Function", "no-new-func", `export const f = new Function("return 1");`],
  ["Function call", "no-new-func", `export const f = Function("return 1");`],
];

// The first lint loads every type, which can take several seconds on a busy machine.
beforeAll(async () => {
  await errorRules("export {};\n", "web/src/App.tsx");
}, 60_000);

describe.each(FILES)("in %s", (file) => {
  test("harmless code passes", async () => {
    expect(await errorRules(`export const label = "innerHTML";\n`, file)).toEqual([]);
  });

  test.each(BANNED)("%s fails", async (_name, rule, code) => {
    expect(await errorRules(code, file)).toContain(rule);
  });

  test("a comment cannot switch a ban off", async () => {
    const code = `/* eslint-disable */\neval("1"); // eslint-disable-line no-eval\n`;
    expect(await errorRules(code, file)).toContain("no-eval");
  });
});

test("dangerouslySetInnerHTML as a JSX attribute fails", async () => {
  const code = `export const A = () => <p dangerouslySetInnerHTML={{ __html: "x" }} />;`;
  expect(await errorRules(code, "web/src/App.tsx")).toContain(HTML);
});
