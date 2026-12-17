# fastdiff / Centshot

Quantised diffusion models served as prebuilt TensorRT engines on serverless GPUs
(Modal), sold as **Centshot**: images and video priced in cents, a receipt on
everything. The repo is `fastdiff`; the product name lives only in
`web/lib/brand.ts`.

This file and the four track files (`web/`, `inference/`, `pipelines/`,
`serverless/CLAUDE.md`) are the single source of the repo's rules. The review bots
(`.coderabbit.yaml`, `.github/workflows/pr-agent.yml`) read them, so a rule changed
here changes what every reviewer checks.

## Repo map

| Path | What it is |
|---|---|
| `web/` | Next.js 16 app on Vercel: marketing site, studio, console, `/v1` API, Postgres (Neon) via Drizzle |
| `inference/` | FastAPI serving app that runs on Modal: SDXL/FLUX TRT engines, previews, upscale, video delivery |
| `pipelines/` | Offline engine builds: quantisation, ONNX export, calibration, the adherence gate. GPU only |
| `serverless/` | Modal app and build wrappers, moderation service, benchmark clients |
| `docs/media/`, `web/scripts/media/`, `web/lib/media/` | Site media: shot lists, gates, review sheets, render and upload scripts, manifest |
| `docs/` | Master prompts, architecture notes, measured results, runbooks |
| `docs/agents/` | How agents work on this repo (roles, prompts, shared state) |
| `scripts/` | Endpoint scripts (`bench.py`, `generate.py`) |

## Tracks, and what counts as verified

Tracks match the CI path filters (`docs/media/` is docs only and has none). An
owner touches only its track's paths.

| Track | Paths | CI | Verified means |
|---|---|---|---|
| web | `web/` | `ci-web.yml` | `pnpm install --frozen-lockfile && pnpm lint && pnpm typecheck && pnpm test && pnpm build`, then `BASE=<preview> node scripts/smoke.mjs`, plus screenshots of every changed page in each state |
| serving | `inference/` | `ci-inference.yml`, `ci-python.yml` | `ruff check .` and `STUDIO_DEMO=true pytest inference -q` (needs ffmpeg); for output changes, returned images finite and non-constant |
| engines | `pipelines/`, `serverless/` | `ci-python.yml` | `ruff check .`, `pytest serverless/tests -q`, `pytest pipelines/tests -q` (CPU torch); GPU work only with an approved budget, promoted only through the gate |
| media | `docs/media/`, `web/scripts/media/`, `web/lib/media/` | `ci-web.yml` | `pnpm test tests/media.test.ts tests/shots.test.ts tests/video-shots.test.ts` in `web/`, a review sheet in `docs/media/review/`, R2 files verified |

Every check is listed per track in `docs/agents/verifier.md`, and the
`/verify-<track>` skills run them. A passing build is not verification.

## Rules for everyone

- **Never use the em dash.** Plain "-" only, in code, docs and commit messages.
- Conventional Commits in the repo's style: `feat(web): what changed, in words`,
  a body that says why. No agent co-author lines.
- Never hand-edit generated files: `web/drizzle/**` (from `pnpm db:generate`),
  `web/pnpm-lock.yaml`, `docs/media/shot-list.md` (from `shots.json`), CHANGELOGs.
- **Never publish a number nobody measured.** A model without a benchmark shows
  "not benchmarked yet". Every price is computed from `web/lib/pricing/config.ts`,
  every market price in `web/lib/pricing/market.ts` is sourced and dated.
- **Every frame of media comes from a model we sell, through the serving engines**,
  recorded with how it was made and what it cost. No real living people: a
  person on screen is fictional (and the prompt says so) or a cleared icon from
  `web/scripts/media/icons.json` (`docs/frontend-rebuild-prompt.md` 18.13).
- **No quantised engine reaches serving without passing its gate**
  (`serverless/modal_build.py::gate_variant`, `pipelines/adherence.py`), wide
  profiles and video engines included.
- **No GPU spend without the founder's approved budget**, per phase, with a written
  estimate first. No `modal run` or `modal deploy` from an agent session.
- Lint and test failures get fixed when you see them, including ones you did not
  cause. A new test must be shown to fail against the pre-fix code.
- Workflows are path-filtered so a Python change does not run the Next.js build,
  and every third-party action is pinned to a commit SHA with its version in a
  comment. Preserve both when editing `.github/workflows/`. `semgrep/semgrep-action`
  is archived: Semgrep runs from its official container.
- Ruff is pinned (`requirements-dev.txt`) because an unpinned release can add rules
  and turn a green branch red with no change of ours. Bump it deliberately.

## Locked decisions

`docs/decisions.md`: every decision locked with the founder, one line each, with
ids (F, V, E). Do not reopen one. A brief that conflicts with one stops and asks.

## Autonomy ladder

| Level | Examples | Who acts |
|---|---|---|
| Auto-merge | Renovate patch/minor with green CI and a pass verdict; lint autofix; broken doc links | Coordinator, after verdict |
| PR for founder | Features, refactors, dependency majors, Semgrep fixes, prompt or doc rewrites | Founder merges |
| Ask first, never alone | Any Modal run or deploy, GPU spend, pricing and credit ledger, auth, moderation policy, `next-auth`, DB migrations to production, anything in `docs/decisions.md` | Founder decides |

**A migration merged to `main` is a migration to production**: the Vercel
production build runs `web/scripts/deploy/migrate.mjs` before `next build`. Any
PR that adds a file under `web/drizzle/` is ask-first.

## How agents work here

`docs/agents/README.md`: triage, coordinator, owners, verifier. Shared state is
only in files:

- `docs/agents/state/triage.md` - today's ranked signals.
- `docs/agents/state/briefs/<id>.md` - one task each, written by the coordinator.
- `docs/status/<track>.md` - each track's state, rewritten every owner session.
- `docs/decisions.md` - locked decisions.

Owners work on `agent/<track>/<id>` in their own worktree, rebase on `main`, and
fill in `.github/pull_request_template.md` honestly, including what they did not
verify.

## Runbooks and references

| Need | Read |
|---|---|
| Deploy, engines, secrets, logs for the image app | `docs/RUNBOOK.md` |
| Video in production: settings, rollout, breaker, turning it off | `docs/video-operations.md` |
| The contract a video serving app must meet | `docs/video-serving.md` |
| Moderation: what checks what | `docs/moderation.md` |
| Web local setup, env, deploy | `web/README.md` |
| Engine build flow | `pipelines/README.md` |
| Why INT8 needs a gate | `docs/int8-prompt-adherence.md`, `docs/int8-sdxl-tensorrt-notes.md` |
| When FP8 pays | `docs/fp8-when-it-pays.md` |
| Product master prompts | `docs/frontend-rebuild-prompt.md`, `docs/video-launch-prompt.md`, `docs/video-engines-prompt.md` |
