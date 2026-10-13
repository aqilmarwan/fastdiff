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
  // /studio is the product again: the creator studio, open without an account.
  // The old compare URLs, and the console playground it replaces, lead there.
  // Temporary (307) for the playground, since the console is being rebuilt.
  async redirects() {
    return [
      { source: "/studio/compare", destination: "/studio", permanent: true },
      { source: "/compare", destination: "/studio", permanent: true },
      { source: "/console/playground", destination: "/studio", permanent: false },
    ];
  },
};

export default nextConfig;
