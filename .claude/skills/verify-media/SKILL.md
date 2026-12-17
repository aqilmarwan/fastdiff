---
name: verify-media
description: Verify a change to the media track (docs/media/, web/scripts/media/, web/lib/media/ - the site's images and clips) the way the verifier does - the media, shot and video-shot tests, every manifest file checked live on media.centshot.ai, then the review sheet, the people rule and the cost record - and print a pass/fail table. Use before opening or approving a PR that touches site media. Read-only; renders nothing.
---

# verify-media

The media track's checks from `docs/agents/verifier.md`. The process is
section 18 of `docs/frontend-rebuild-prompt.md` and the gates in `docs/media/`.

**This skill renders, uploads and deletes nothing.** Renders need an approved
estimate; uploads and removals are the owner's, after gate 2.

## 1. Mechanical checks

```bash
.claude/skills/verify-media/checks.sh
```

Runs `tests/media.test.ts`, `tests/shots.test.ts` and `tests/video-shots.test.ts`,
then `pnpm media:upload --verify-only`: a HEAD of every file the manifest lists,
on `https://media.centshot.ai`, checking status, size, type, cache lifetime and
CORS. No credentials needed. Prints a table, exits non-zero on any FAIL.

## 2. Judgment checks

- **Review sheet.** A batch that adds media has its sheet in
  `docs/media/review/<round>/` and the founder's gate 2 approval recorded.
  Without it: **needs-founder**.
- **People.** Any person on screen is fictional and the prompt says so; icons are
  public-domain artworks or long-dead historical figures only, inside the
  guardrails of section 18.1. No originals shown on the site.
- **Truth.** Every new manifest item records the model, mode, prompt, seed and
  what it cost, and was made through the serving engines (not diffusers).
  Post-processing is disclosed in its `post`.
- **Spend.** `docs/media/production-log.md` records the batch's actual GPU spend
  against its approved estimate and the pass's cap ($50 images, $100 video
  snippets).
- **Look.** Open the new media where the site shows it, at 1440 and 390 px,
  with and without reduced motion. Anything that clearly looks off is a FAIL.

## 3. Report

One table, every row pass / FAIL / not run, with its evidence. Overall pass only
if every row passed.
