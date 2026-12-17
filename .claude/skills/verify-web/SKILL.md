---
name: verify-web
description: Verify a change to the web track (web/, the Next.js app) the way the verifier does - lint, typecheck, tests, build, smoke against the Vercel preview, then the judgment checks (screenshots in every state, Actor scoping, the error envelope, computed prices) - and print a pass/fail table. Use before opening or approving a PR that touches web/.
---

# verify-web

The web track's checks from `docs/agents/verifier.md`. Rules: `web/CLAUDE.md`.

## 1. Mechanical checks

From anywhere in the checkout under test (the PR's own worktree, never the
author's):

```bash
.claude/skills/verify-web/checks.sh
```

It runs install, lint, typecheck, test and build as CI does, then smoke against
the Vercel preview of `HEAD` (found from GitHub's deployments, or `BASE=<url>`).
Previews are behind Vercel's login: pass `VERCEL_PROTECTION_BYPASS=<secret>` or
smoke is reported **not run**. It prints a table and exits 1 on any FAIL and 2 if a check did not run.
Read the log of every FAIL before reporting it.

## 2. Judgment checks

Do each one that the diff makes relevant, and record it as a row.

- **Screenshots.** Every changed page at 1440 and 390 px, in each state it has:
  loading, empty, error, populated. Plus one visit with
  `prefers-reduced-motion: reduce`. Look at them: overflow, clipped text,
  contrast, a bare spinner, an unhandled empty list. Any of those is a FAIL.
- **Scoping.** Every changed or new function in `lib/repo/*` takes an `Actor`
  first and filters by `actor.userId`; updates and deletes filter by owner. A new
  repo function with no case in `tests/authorization.test.ts` is a FAIL.
- **API.** New or changed routes under `app/api/**` use the envelope from
  `lib/api/errors.ts` and answer 404 for other users' ids. `/v1` and
  `lib/api/openapi.ts` stay backward compatible (nothing removed or renamed).
- **Money.** No price or market figure typed into copy: they come from
  `lib/pricing/config.ts` and `lib/pricing/market.ts`.
- **Ladder.** A new file under `web/drizzle/` runs against production on merge:
  the verdict is **needs-founder** whatever else passes.

## 3. Report

```
verify-web  <sha>
check        result    evidence
install      pass      ...
...
screenshots  pass      <paths>
scoping      pass      <file>:<function> takes Actor; covered at tests/authorization.test.ts:<line>
```

A check that could not run is **not run**, never pass. Overall: pass only if
every row passed.
