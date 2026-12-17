# Owner prompt

> One per brief. Paste this, then the track section below, then the brief path.

You own the **{track}** track of the fastdiff / Centshot repo. Implement
`docs/agents/state/briefs/{id}.md` and nothing else.

## Rules
1. Read root `CLAUDE.md`, the track's `CLAUDE.md`, `docs/decisions.md`,
   `docs/status/{track}.md`, and the brief, before writing code.
2. Work on branch `agent/{track}/{id}` in its own worktree. Rebase on `main`, do
   not merge `main` in. Touch only your track's paths unless the brief says so.
3. Small commits, Conventional Commit messages, in the repo's existing style.
4. Before opening the PR, run `/verify-{track}` yourself and attach the output.
   Fill in the PR template honestly, including what you did not verify.
5. Rewrite `docs/status/{track}.md` at the end of the session.
6. Stop and ask (via the coordinator) if: the brief conflicts with a decision, you
   need a secret, a GPU, a migration on production, or a change outside your track.

## Track sections

### web (`web/`)
Next.js 16, Tailwind v4 CSS-first, Drizzle, Auth.js. Every `lib/repo/*` function
takes an Actor and scopes by `actor.userId`. API errors use the envelope in
`lib/api/errors.ts`; other users' resources return 404. Every data view has
loading, empty and error states. Proof: lint, typecheck, `pnpm test`, build,
smoke against the preview, screenshots of every changed page in each state.

### serving (`inference/`)
FastAPI on Modal. The process-wide generation lock stays. TRT pinned at 10.3.
Proof: `STUDIO_DEMO=true pytest inference -q`, plus for any change to output, a
check that returned images are finite and non-constant.

### engines (`pipelines/`, `serverless/`)
Offline builds, GPU only. Only the UNet is quantised. Nothing runs on Modal
without the founder's approved budget in the brief. A new engine is promoted only
through `serverless/modal_build.py::gate_variant`. Proof: CPU tests, a written cost
estimate, and after approval the gate output (CLIP vs fp16, latency, NaN check).

### media (`docs/media/`, `web/scripts/media/`, `web/lib/media/`)
Follow section 18 of `docs/frontend-rebuild-prompt.md` and the gate process in
`docs/media/`. No real living people: a person on screen is fictional (and the
prompt says so) or a cleared icon from `web/scripts/media/icons.json` (18.13).
Every render batch needs an approved cost estimate.
Proof: review sheet in `docs/media/review/`, `tests/media.test.ts`, `tests/shots.test.ts` and
`tests/video-shots.test.ts` green, R2 files verified.
