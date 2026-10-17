Fonts for the generated Open Graph images (app/**/opengraph-image.tsx) and
the social cuts' burned-in text (scripts/media/social.mts). The
image renderer (satori, behind next/og) needs static font files, not the
variable faces next/font serves the site, so these are the matching static
instances of the display face.

- ArchivoExpanded-ExtraBold.ttf: `.display` (weight 800, width 125%)
- Archivo-Medium.ttf: small text

From github.com/Omnibus-Type/Archivo (master, fonts/ttf), fetched 2026-10-16.
SIL Open Font License 1.1, Copyright 2020 The Archivo Project Authors.

- GeistMono-Medium.ttf: the live ticker and receipt figures (`font-mono`),
  where digits must not change width as they count

From Google Fonts (Geist Mono, v6, weight 500), fetched 2026-10-17.
SIL Open Font License 1.1, Copyright 2024 The Geist Project Authors
(github.com/vercel/geist-font).
