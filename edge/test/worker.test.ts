// Runs the real wrangler.jsonc and the built web/dist behind Cloudflare's local asset router,
// so these tests see what a browser would see, including files that never reach Worker code.
import { afterAll, beforeAll, expect, test } from "vitest";
import { createTestHarness } from "wrangler";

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

test("a built JS file is served", async () => {
  const response = await server.fetch(scriptPath);

  expect(response.status).toBe(200);
  expect(response.headers.get("Content-Type")).toMatch(/javascript/);
});
