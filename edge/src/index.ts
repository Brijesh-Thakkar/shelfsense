import { SECURITY_HEADERS } from "./security-headers";

function json(
  body: Record<string, unknown>,
  status: number,
  contentType = "application/json",
  extraHeaders: Record<string, string> = {},
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      ...extraHeaders,
      ...SECURITY_HEADERS,
      "Content-Type": contentType,
      "Cache-Control": "no-store",
    },
  });
}

// RFC 9457, the one error format this project uses.
function problem(
  status: number,
  title: string,
  detail: string,
  extraHeaders?: Record<string, string>,
): Response {
  return json(
    { type: "about:blank", title, status, detail },
    status,
    "application/problem+json",
    extraHeaders,
  );
}

export default {
  fetch(request) {
    const { pathname } = new URL(request.url);

    if (pathname === "/edge-health") {
      if (request.method !== "GET" && request.method !== "HEAD") {
        return problem(405, "Method Not Allowed", "Use GET.", { Allow: "GET, HEAD" });
      }
      return json({ status: "ok" }, 200);
    }

    if (pathname === "/api" || pathname.startsWith("/api/")) {
      return problem(503, "Service Unavailable", "The API does not exist yet.");
    }

    // Cloudflare calls the Worker for any other path only when no static file matches it.
    return problem(404, "Not Found", "Nothing exists at this address.");
  },
} satisfies ExportedHandler<Env>;
