/**
 * GET /docs -- interactive API reference.
 *
 * Scalar renders the live OpenAPI document from /api/openapi, so the docs are
 * always whatever the server currently validates. Nothing to regenerate, nothing
 * to keep in step.
 *
 * The theme maps Scalar's variables onto the same palette as the rest of the app
 * (see app/globals.css). Kept as literal values rather than `var(--color-*)`
 * because this HTML is served standalone and never loads our stylesheet.
 */

import { ApiReference } from "@scalar/nextjs-api-reference";

const customCss = `
.light-mode, .dark-mode {
  --scalar-background-1: #060908;
  --scalar-background-2: #0a0e0c;
  --scalar-background-3: #0e1312;
  --scalar-border-color: #ffffff1f;

  --scalar-color-1: #e7ece9;
  --scalar-color-2: #92a19a;
  --scalar-color-3: #5a655f;
  --scalar-color-accent: #3ecf8e;
  --scalar-background-accent: #14805c26;

  --scalar-color-green: #3ecf8e;
  --scalar-color-red: #f87171;
  --scalar-color-yellow: #fbbf24;

  --scalar-radius: 8px;
  --scalar-radius-lg: 12px;
  --scalar-font: var(--font-geist-sans), ui-sans-serif, system-ui, sans-serif;
  --scalar-font-code: var(--font-geist-mono), ui-monospace, monospace;
}
.scalar-app { background: #060908; }
`;

export const GET = ApiReference({
  url: "/openapi.json",
  theme: "none",
  darkMode: true,
  hideDarkModeToggle: true,
  customCss,
  metaData: {
    title: "fastdiff API reference",
    description: "Quantised SDXL image generation with server-measured metrics.",
  },
});
