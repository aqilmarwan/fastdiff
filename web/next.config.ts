import type { NextConfig } from "next";
import { fileURLToPath } from "node:url";

const nextConfig: NextConfig = {
  // Self-contained server bundle for a slim Docker runtime image.
  output: "standalone",
  // Pin the workspace root to this app so the dev/build server doesn't pick up
  // an unrelated lockfile higher up the filesystem.
  turbopack: {
    root: fileURLToPath(new URL(".", import.meta.url)),
  },
  // Handlers live under app/api/** by convention, but the published API is
  // versioned at the root: /v1/generations, not /api/v1/generations. Rewrites
  // keep the file layout conventional and the URLs clean, and they are what the
  // OpenAPI document and every docs snippet describe.
  async rewrites() {
    return [
      { source: "/v1/:path*", destination: "/api/v1/:path*" },
      { source: "/health", destination: "/api/health" },
      { source: "/openapi.json", destination: "/api/openapi" },
    ];
  },
  // The studio used to be the whole site. `/` is now the API landing page and
  // the studio lives under /studio, so anything already linking to /compare
  // keeps working instead of 404ing.
  async redirects() {
    return [{ source: "/compare", destination: "/studio/compare", permanent: true }];
  },
};

export default nextConfig;
