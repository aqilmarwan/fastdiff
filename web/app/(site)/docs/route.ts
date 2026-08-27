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
 *
 * That standalone-ness applies to fonts too, which is easy to miss: this page is
 * a route handler, so it never renders through app/layout.tsx and never gets the
 * class that defines next/font's `--font-*` variables. Pointing `--scalar-font`
 * at one of them silently resolved to nothing, and the whole API reference fell
 * back to the browser's default sans while every other page rendered in the real
 * typeface. So the font is @imported here and named literally, for the same
 * reason the colors are.
 */

import { ApiReference } from "@scalar/nextjs-api-reference";

// Must lead the stylesheet -- @import is only valid before other rules.
const customCss = `
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:ital,wght@0,400..700;1,400..700&display=swap');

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
  --scalar-font: 'Public Sans', ui-sans-serif, system-ui, sans-serif;
  --scalar-font-code: 'SF Mono', 'Monaco', 'Inconsolata', 'Fira Code', ui-monospace, monospace;
}
.scalar-app { background: #060908; }

/* Same type system as the rest of the site (app/globals.css): -0.02em tracking
   on proportional text, headings at 500 rather than bold, 1.6 prose leading.
   Restated rather than shared, because this page cannot see that stylesheet. */
.scalar-app {
  letter-spacing: -0.02em;
  line-height: 1.6;
}
.scalar-app h1, .scalar-app h2, .scalar-app h3, .scalar-app h4 {
  font-weight: 500;
  letter-spacing: -0.02em;
  line-height: 1.15;
}
/* Fixed-advance text must not inherit the negative tracking. */
.scalar-app code, .scalar-app pre {
  letter-spacing: normal;
}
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
