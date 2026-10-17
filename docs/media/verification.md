# Phase M verification (M5)

Run on 2026-10-17 against a production build (`next build && next start`)
serving the approved media locally (`NEXT_PUBLIC_MEDIA_LOCAL=1`), with the
inference service's demo plane behind it. Scripts are throwaway Playwright
runs; the numbers below are what they measured.

## Every surface, every width, both engines

Home, studio, pricing and models at 1440, 1280, 1024, 768 and 390 px, in
Chromium (Chrome) and WebKit: 40 page loads, each scrolled top to bottom.

- No horizontal overflow at any width.
- No console errors, except a 404 for `/_vercel/insights/script.js`, Vercel
  Analytics' loader, which exists only on Vercel hosting.
- Fixed on the way: the pricing table hid every price at phone width (it
  scrolled sideways inside a 40rem minimum); phones now get one mode per row.
  The home page's four modes sat three across with one orphan; they now sit
  in one row.

## Reduced motion, Save-Data and the pause control

| Visit | Stage playing | Loops playing | Video elements |
|---|---|---|---|
| Default | 1 | 4 | 4 |
| `prefers-reduced-motion: reduce` | 0 | 0 | 0 |
| Save-Data (`navigator.connection.saveData`) | 0 | 0 | 0 |
| Default, after "Pause motion" | 0 | 0 | (label reads "Play motion") |

Reduced motion and Save-Data render the complete page: every item stands as
its poster with its receipt.

## Keyboard

The first eight stops of a tab walk on the home page -- Skip to content, the
logo, Studio, Pricing, Models, API, Sign in, Start free -- each draw a visible
focus outline.

## Speed and stability on throttled networks

Cold cache, three runs each, LCP and CLS from the browser's own observers, INP
from opening the feed's Motion tab.

| Profile | LCP | LCP element | CLS | INP | First two screens |
|---|---|---|---|---|---|
| Phone: 390 px at 3x, 1.6 Mbps / 150 ms (slow 4G), CPU 4x slower | 1.01 s | the stage's tall poster (AVIF) | 0.021 | 64-104 ms | 1.20 MB |
| Desktop: 1440 px, 9 Mbps / 170 ms | 0.53 s | the stage's wide poster (AVIF) | 0.000 | 32-48 ms | 1.27 MB |

Targets: LCP under 2.0 s with the hero poster as the LCP element; CLS under
0.1; media in the first two screens under 2.5 MB on phones and 6 MB on
desktops. All met.

Fixed on the way, found by these measurements:

- **The stage flickered.** Resolve restarted playback on every render (its
  cycle callback was a fresh function each time), hiding and printing the
  receipt every frame once a clip landed: CLS 1.15 on phones. Fixed, and the
  receipt now keeps its space while hidden.
- **Phones downloaded the desktop poster.** Both breakpoint copies of the
  stage fetched their posters. Each now loads lazily behind a media-scoped
  preload: phone LCP went from 1.70 s to 1.01 s.

## Flash check

Every Resolve, loop and morph passed WCAG 2.3.1 (no more than three large
luminance swings in any second) when it was encoded; the encoders refuse
anything that does not.
