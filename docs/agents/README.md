# Agent operating plan

How the agents working on this repo are organised. Adapted from Lauren Tan's
outer-loop / coordinator / owner / verifier setup, scaled for one founder, light
traffic, and paid GPUs.

## Roles

| Role | Prompt | Writes code? | Runs |
|---|---|---|---|
| Triage | `triage.md` | No | Scheduled, daily |
| Coordinator | `coordinator.md` | No | Scheduled after triage, or on demand |
| Owner x4 | `owner.md` + track section | Yes, own track only | Per brief, cloud session, own branch |
| Verifier | `verifier.md` | No (tests only) | Fresh session per PR |
| Founder | - | - | Merges, GPU spend, locked decisions |

Tracks match the CI path filters: **web** (`web/`), **serving** (`inference/`),
**engines** (`pipelines/`, `serverless/`), **media** (`docs/media/`,
`web/scripts/media/`, `web/lib/media/`).

## Flow

```
signals ─▶ Triage ─▶ docs/agents/state/triage.md
                         │
                         ▼
                   Coordinator ─▶ docs/agents/state/briefs/<id>.md
                         │
                         ▼
                 Owner (branch agent/<track>/<id>) ─▶ PR + proof
                         │
                         ▼
                 Verifier (fresh) ─▶ verdict comment on PR
                         │
                         ▼
            Coordinator records verdict ─▶ Founder merges
```

Any new commit on the PR invalidates the verdict; the verifier runs again.

## Shared files (the only handoff channel)

- `CLAUDE.md` (root and one per track): invariants and commands. Source of truth
  for the review bots as well.
- `docs/agents/state/triage.md`: today's ranked signals. Rewritten, not appended.
- `docs/agents/state/briefs/<id>.md`: one per task, written by the coordinator.
- `docs/status/<track>.md`: each owner's current state, under 60 lines,
  rewritten at the end of every session.
- `docs/decisions.md`: locked decisions, one line each, with a link to the reason.

## Autonomy ladder

| Level | Examples | Who acts |
|---|---|---|
| Auto-merge | Renovate patch/minor with green CI and a pass verdict; lint autofix; broken doc links | Coordinator, after verdict |
| PR for founder | Features, refactors, dependency majors, Semgrep fixes, prompt or doc rewrites | Founder merges |
| Ask first, never alone | Any Modal run or deploy, GPU spend, pricing and credit ledger, auth, moderation policy, `next-auth`, DB migrations to production, anything in `docs/decisions.md` | Founder decides |

## Build order

1. Run `00-bootstrap.md` once: `CLAUDE.md` files, permissions, hooks, verify
   skills, status files, ruff config.
2. Start using the verifier on every PR by hand for a week.
3. Turn on the triage schedule.
4. Turn on the coordinator. Add parallel workers only when the verifier keeps up.
