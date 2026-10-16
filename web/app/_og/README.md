Fonts for the generated Open Graph images (app/**/opengraph-image.tsx). The
image renderer (satori, behind next/og) needs static font files, not the
variable faces next/font serves the site, so these are the matching static
instances of the display face.

- ArchivoExpanded-ExtraBold.ttf: `.display` (weight 800, width 125%)
- Archivo-Medium.ttf: small text

From github.com/Omnibus-Type/Archivo (master, fonts/ttf), fetched 2026-10-16.
SIL Open Font License 1.1, Copyright 2020 The Archivo Project Authors.
