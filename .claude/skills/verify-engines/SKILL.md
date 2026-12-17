---
name: verify-engines
description: Verify a change to the engines track (pipelines/ and serverless/, the offline engine builds and Modal wrappers) the way the verifier does - ruff, serverless and pipelines tests on CPU, the gate and promotion rules - and print a pass/fail table. Any GPU step (a build, a gate run) stops at a written cost estimate and never runs. Use before opening or approving a PR that touches pipelines/ or serverless/.
---

# verify-engines

The engines track's checks from `docs/agents/verifier.md`. Rules:
`pipelines/CLAUDE.md`, `serverless/CLAUDE.md`.

**This skill never runs anything on Modal or a GPU.** Not `modal run`, not
`modal deploy`, not a "quick" probe. The settings deny them; do not look for a
way round.

## 1. Mechanical checks (CPU)

```bash
.claude/skills/verify-engines/checks.sh
```

Runs `ruff check .`, `pytest serverless/tests -q`, and `pytest pipelines/tests -q`
when CPU torch is installed (`pipelines/requirements-test.txt`; otherwise **not
run**). If the branch changes an `inference/*.yaml` catalog it adds a row that
needs gate output. Prints a table, exits 1 on any FAIL and 2 if a check did not run.

## 2. Judgment checks

- **Quantisation scope.** Only the UNet (or video transformer) is quantised; the
  VAE and text encoders stay FP16/bf16. Keep-lists still go through
  `disable_fp8_on_fragile_layers` with `min_expected`.
- **Promotion.** A new or changed engine reaches serving only through
  `serverless/modal_build.py::gate_variant` (or the video harness). The PR must
  carry the gate output: CLIP vs fp16 (or the temporal metrics vs bf16), latency,
  and a NaN check. Missing output is a FAIL.
- **Calibration vs scoring.** Prompt sets used to calibrate and to score are
  disjoint, asserted by a test.
- **Budget.** The brief carries a founder-approved GPU budget for any GPU work in
  the PR, and the PR reports actual spend against it.

## 3. GPU steps: estimate, print, stop

When verification would need a GPU (a build, a gate run, a re-measure), do not
run it. Print this and stop:

```
GPU step not run: <what, e.g. gate_variant --engine int8-base>
  card          <L40S | H200>        $/hour  <from Modal pricing, dated>
  estimate      <minutes> min x <runs>  =  $<total>
  basis         <the measured run this is scaled from, with its link>
  approved      $<budget in the brief, or "none">
Needs the founder's go-ahead before it runs.
```

Record it as a **not run** row. The verdict is at best **needs-founder**.

## 4. Report

One table, every row pass / FAIL / not run, with its evidence line. Overall
pass only if every row passed.
