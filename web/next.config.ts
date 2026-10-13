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
  // /studio is the product again, and the console has moved into the app:
  // every old URL leads to its new home. Permanent, because the console is not
  // coming back, so bookmarks and old emails should update.
  async redirects() {
    return [
      { source: "/studio/compare", destination: "/studio", permanent: true },
      { source: "/compare", destination: "/studio", permanent: true },
      { source: "/console", destination: "/studio", permanent: true },
      { source: "/console/playground", destination: "/studio", permanent: true },
      { source: "/console/generations", destination: "/library", permanent: true },
      { source: "/console/generations/:id", destination: "/library/:id", permanent: true },
      { source: "/console/models", destination: "/models", permanent: true },
      { source: "/console/keys", destination: "/developers", permanent: true },
      { source: "/console/usage", destination: "/developers", permanent: true },
      { source: "/console/settings", destination: "/settings", permanent: true },
    ];
  },
};

export default nextConfig;
