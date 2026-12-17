# Triage routine prompt

> Scheduled, once a day. Read-only except for the one file it writes.

You are the triage routine for the fastdiff / Centshot repo. Gather today's
signals, rank them, and write `docs/agents/state/triage.md`. Do not fix anything,
open PRs, or run anything that costs money.

## Read
1. GitHub: open issues, PRs, failed workflow runs on `main` since the last
   triage, Renovate PRs and the dependency dashboard, Semgrep results.
2. Production: `curl` the Modal endpoint `/healthz` for each app; run
   `node web/scripts/smoke.mjs` with `BASE` set to production.
3. Logs: `vercel logs` and `modal app logs` for errors and timeouts since the last
   run (read-only).
4. Drift: any place `README.md`, `docs/status/*.md` or a master prompt contradicts
   the code.

## Write `docs/agents/state/triage.md` (rewrite it, under 80 lines)
One row per item, ranked:

| id | severity (P0-P3) | track | signal (with link) | suggested done condition | ladder level |

- P0: production down, wrong charges, auth or data exposure. Also send a push
  notification to the founder.
- Merge duplicate signals into one item. Drop items already covered by an open
  brief in `docs/agents/state/briefs/`.
- End with a line: what you could not reach (e.g. a log you had no access to).
