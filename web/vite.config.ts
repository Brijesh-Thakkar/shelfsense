import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react()],
  build: {
    // Inlined assets become data: URLs, which the Content-Security-Policy blocks.
    assetsInlineLimit: 0,
  },
  test: {
    environment: "jsdom",
  },
});
