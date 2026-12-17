# serverless: rules for this track (engines)

Modal wrappers that build, gate and serve engines (`modal_*_build.py`,
`modal_*_app.py`), the moderation service, and benchmark clients. Every Modal
entry point here costs money. Root `CLAUDE.md` has the cross-repo rules; the
quantisation and gate rules are in `pipelines/CLAUDE.md`.

## Money and production
- **Agents never `modal run` or `modal deploy`.** Deploys are manual, by the founder
  (`docs/RUNBOOK.md`). Read-only `modal app list`, `modal app logs`,
  `modal volume ls` and `modal container list` are fine.
- Any GPU run needs the founder's approved budget in the brief, with a written
  estimate first, and the PR reports actual spend against it.
- The SDXL app (`modal_app.py`) is always warm (`min_containers=1`) on an L40S:
  every change to its scaling knobs changes the monthly bill. Video apps scale to
  zero (decision V9).
- Secrets are named in `docs/RUNBOOK.md` and `docs/video-serving.md`; never print
  or commit a value.

## Builds and promotion
- `modal_build.py::gate_variant` is the only path from a staged bundle to the
  serving Volume: it judges against fp16 and promotes only on a pass. A new engine
  is never copied into `fastdiff-engines` by hand.
- A bf16 FLUX.1 bundle needs about 36 GB, so FLUX cannot share a card with SDXL:
  separate apps on purpose.
- `modal_diag.py::compare_recipes` answers "which recipe keeps the prompt" in
  minutes. Run it (with a budget) before a multi-hour build.
- Phase 0 probes (`modal_qwen_build.py::qwen_config` pattern) read shapes off
  config files and materialise on the meta device: no weight download.

## Moderation
- `moderation_policy.py` is the policy; `moderation_service.py` serves it on Modal
  CPU (`fastdiff-moderation`). Self-hosted open classifiers only: user images never
  leave our infrastructure (decision V18). Thresholds are ask-first.
  `docs/moderation.md` says what checks what.

## Tests
- `serverless/tests` are stdlib-only, run on every PR in `ci-python.yml`, and take
  under a second. Keep them that way: no torch, no modal import at module level.

## Verify
`ruff check .` from the repo root and `pytest serverless/tests -q`. GPU steps:
print the cost estimate and stop. `/verify-engines` runs them.
