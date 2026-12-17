---
name: verify-serving
description: Verify a change to the serving track (inference/, the FastAPI app on Modal) the way the verifier does - ruff, the demo-plane test suite, the generation lock and TRT pin invariants, and for output changes a check that returned images or frames are finite and non-constant - and print a pass/fail table. Use before opening or approving a PR that touches inference/. CPU only.
---

# verify-serving

The serving track's checks from `docs/agents/verifier.md`. Rules:
`inference/CLAUDE.md`. Nothing here touches Modal or a GPU.

## 1. Mechanical checks

```bash
.claude/skills/verify-serving/checks.sh
```

Runs `ruff check .`, `STUDIO_DEMO=true pytest inference -q` (needs `ffmpeg`;
three tests need torch, as in CI), and two invariant checks: the `_generating`
lock is still declared and taken in `inference/main.py`, and
`tensorrt==10.3.0` is still pinned. Prints a table, exits non-zero on any FAIL.

## 2. Judgment checks

- **Output.** If the diff can change what is returned (pipelines, schedulers,
  previews, upscale, delivery), call the changed path on the demo plane through
  `fastapi.testclient.TestClient(main.app)` with `STUDIO_DEMO=true`, decode every
  returned image or frame, and assert it is finite and non-constant:
  ```python
  arr = np.asarray(Image.open(io.BytesIO(png_bytes)), dtype=np.float32)
  assert np.isfinite(arr).all() and arr.std() > 0
  ```
  A real-plane render needs a GPU: record it as **not run**, never start one.
- **Lock.** Read the diff around `_generating` and `_until_done`: the lock must
  stay held until the worker thread returns, even on cancellation
  (`tests/test_cancellation.py`).
- **Contracts.** A change to `/variants`, `/generate` or video submit/delivery
  matches `docs/video-serving.md` and what `web/lib/api/inference.ts` and
  `web/lib/video/backend.ts` send. Prompts over an engine's text budget are
  refused (422 `prompt_too_long`), never truncated.
- **Catalogs.** A new entry in `inference/*.yaml` needs gate output in the PR;
  without it the verdict is **needs-founder**.

## 3. Report

One table, every row pass / FAIL / not run, with the line that shows it. Overall
pass only if every row passed.
