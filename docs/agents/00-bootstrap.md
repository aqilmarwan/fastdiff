# Bootstrap: one-time setup prompt

> Hand this to one Claude Code session at the repo root. It builds the ground the
> other agents stand on. CPU only: no Modal, no GPU, no deploys.

## Your job

Set up the repo so that several agents can work on it in parallel and every
change can be verified by an agent that did not write it. Open one PR per numbered
step, on branch `agent/bootstrap/<step>`. Do not touch product code except where a
step says so.

## Steps

### 1. `CLAUDE.md` files
Write a root `CLAUDE.md` (under 150 lines) and one each in `web/`, `inference/`,
`pipelines/`, `serverless/` (under 80 lines each).

- Root: repo map, the four tracks, the commands that count as verified per track,
  the autonomy ladder from `docs/agents/README.md`, and pointers to the runbooks.
- Per track: invariants. Source them from `.coderabbit.yaml` path_instructions,
  the PR-Agent `EXTRA_INSTRUCTIONS` in `.github/workflows/pr-agent.yml`, and the
  comments in `.github/workflows/*.yml`. Move them, do not paraphrase them into
  something weaker.
- Then shorten `.coderabbit.yaml` and the PR-Agent instructions to point at these
  files, so the rules live in one place.

**Done when:** every invariant that was in the bot configs is in a `CLAUDE.md`,
and the bot configs reference them.

### 2. Decisions log
Create `docs/decisions.md`: one line per locked decision from section 2 of
`docs/frontend-rebuild-prompt.md`, `docs/video-launch-prompt.md` and
`docs/video-engines-prompt.md`, each with a link to its reasoning. Do not change
any decision.

### 3. Status files
Create `docs/status/{web,serving,engines,media}.md`, under 60 lines each: what is
shipped, what is in progress, what is blocked and on whom, next three tasks. Build
them from the code and git log, not from the master prompts' Status sections,
and list every place a master prompt or the README disagrees with the code.

### 4. Permissions and hooks
Rewrite `.claude/settings.json`:
- allow: `pytest *`, `ruff check *`, `ruff format *`, `pnpm lint`, `pnpm test`,
  `pnpm build`, `pnpm typecheck`, `node scripts/smoke.mjs*`, read-only `git` and
  `gh api` GETs, and the existing `modal ... list/logs/ls` reads.
- deny: `modal deploy*`, `modal run*`, `drizzle-kit push*`, `pnpm db:push*`,
  `pnpm db:migrate*`, `git push --force*`, `rm -rf*`, `vercel --prod*`.
- PostToolUse hook on Edit/Write: ruff on changed `.py`, eslint on changed
  `.ts/.tsx`.

### 5. Pin the tools
Add a root `pyproject.toml` with `[tool.ruff]` selecting exactly what CI runs
today (`E4, E7, E9, F`), pin ruff in a dev requirements file used by CI, and pin
pnpm and Node in `ci-web.yml` to `packageManager` and `.nvmrc`.

**Done when:** a fresh machine with a different global ruff gets the same result
as CI.

### 6. Verify skills
Create `.claude/skills/verify-web`, `verify-serving`, `verify-engines`,
`verify-media`, each a SKILL.md that runs the checks listed in
`docs/agents/verifier.md` for that track and prints a pass/fail table.
`verify-engines` must stop and print the cost estimate before any GPU step.

### 7. CI gaps
- New job: run `web/scripts/smoke.mjs` against the Vercel preview URL on PRs that
  touch `web/`.
- New weekly job: `pipelines/tests` with CPU torch, or split the torch-free tests
  out so they run on every PR.
- Add a PR template with: what changed, what I verified and how, what I did not
  verify.

## Stop and report
Stop and ask the founder if any step would change behaviour, a price, a decision
in `docs/decisions.md`, or would need a secret or a GPU.
