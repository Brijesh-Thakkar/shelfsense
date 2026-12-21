import { render, screen } from "@testing-library/react";
import { expect, test } from "vitest";

import indexHtml from "../index.html?raw";
import { App } from "./App";

test("the page has one h1 and says that nothing is measured yet", () => {
  render(<App />);

  const headings = screen.getAllByRole("heading", { level: 1 });
  expect(headings.map((heading) => heading.textContent)).toEqual(["ShelfSense"]);
  expect(screen.getByRole("main").textContent).toContain(
    "In development. No results measured yet.",
  );
});

test("the HTML shell has a language and a title", () => {
  const shell = new DOMParser().parseFromString(indexHtml, "text/html");

  expect(shell.documentElement.lang).toBe("en");
  expect(shell.title).toBe("ShelfSense");
});
