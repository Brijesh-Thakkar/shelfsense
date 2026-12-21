# 0002: Static React app behind a Worker

Date: 2026-12-22. Status: accepted.

## Choice

- `web/` builds to plain static files with Vite. `edge/` is one Cloudflare Worker that serves them
  and will forward `/api/*`.
- Files are served without running the Worker. Their security headers come from
  `web/public/_headers`; the Worker sets the same headers on its own responses. A test compares both.

## Why

- Pages only show prepared results, so nothing needs rendering on a server.
- Static files leave far less to attack or patch than a server framework.
- Static requests are free and unlimited. Worker requests share a daily limit, and running the
  Worker first would return 429 for the whole site once it is used up.
- One public address means no CORS.

## Rejected

- **Next.js:** its server features are not needed, and its 2026 security fixes show the upkeep.
- **Worker in front of every file:** one place for headers, but it spends the daily limit on files.
- **TypeScript 7:** typescript-eslint supports only versions below 6.1, so we use 6.0.
