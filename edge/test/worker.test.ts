// Runs the real wrangler.jsonc and the built web/dist behind Cloudflare's local asset router,
// so these tests see what a browser would see, including files that never reach Worker code.
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { createTestHarness } from "wrangler";

import { SECURITY_HEADERS } from "../src/security-headers";

const server = createTestHarness({
  root: `${import.meta.dirname}/..`,
  workers: [{ configPath: "./wrangler.jsonc" }],
});

let scriptPath: string;

beforeAll(async () => {
  await server.listen();
  const html = await (await server.fetch("/")).text();
  const match = /<script[^>]+src="(\/assets\/[^"]+\.js)"/.exec(html);
  if (match?.[1] === undefined) {
    throw new Error("web/dist/index.html loads no script: build web first");
  }
  scriptPath = match[1];
}, 60_000);

afterAll(async () => {
  await server.close();
});

test("GET /edge-health answers 200", async () => {
  const response = await server.fetch("/edge-health");

  expect(response.status).toBe(200);
  expect(response.headers.get("Content-Type")).toBe("application/json");
  expect(await response.json()).toEqual({ status: "ok" });
});

test.each(["/api", "/api/v1/overview"])("%s answers 503 as problem+json", async (path) => {
  const response = await server.fetch(path);

  expect(response.status).toBe(503);
  expect(response.headers.get("Content-Type")).toBe("application/problem+json");
  expect(await response.json()).toMatchObject({ status: 503, title: "Service Unavailable" });
});

test("the policy starts from nothing and allows only 'self'", () => {
  const [first, ...rest] = SECURITY_HEADERS["Content-Security-Policy"].split("; ");

  expect(first).toBe("default-src 'none'");
  expect(rest).toContain("frame-ancestors 'none'");
  for (const directive of rest) {
    expect(directive).toMatch(/^[a-z-]+ '(self|none)'$/);
  }
});

describe("security headers", () => {
  const CASES: [name: string, path: () => string, method: string, status: number][] = [
    ["the HTML page", () => "/", "GET", 200],
    ["a JS file", () => scriptPath, "GET", 200],
    ["a redirect made by the asset router", () => "/index.html", "GET", 307],
    ["a method the asset router refuses", () => "/", "POST", 405],
    ["the health route", () => "/edge-health", "GET", 200],
    ["a method the health route refuses", () => "/edge-health", "POST", 405],
    ["the missing API", () => "/api/v1/overview", "GET", 503],
    ["an unknown path", () => "/nope", "GET", 404],
  ];

  test.each(CASES)("are on %s", async (_name, path, method, status) => {
    const response = await server.fetch(path(), { method, redirect: "manual" });
    await response.arrayBuffer();

    expect(response.status).toBe(status);
    const sent = Object.keys(SECURITY_HEADERS).map((name) => [name, response.headers.get(name)]);
    expect(Object.fromEntries(sent)).toEqual(SECURITY_HEADERS);
  });
});
