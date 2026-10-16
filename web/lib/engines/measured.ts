/**
 * Measured engine facts the marketing pages cite, each with where it was
 * measured. Never typed into JSX: a number on the site traces to here, and
 * here traces to a report (docs/frontend-rebuild-prompt.md, invariants).
 */

export const INT8_VS_FP16 = {
  /** Warm denoise time of one 1024x1024 image at 30 steps on an L40S. */
  int8Ms: 1819,
  fp16Ms: 2489,
  /** Mean CLIP score on the 16 held-out adherence prompts (pipelines/adherence.py). */
  int8Clip: 29.31,
  fp16Clip: 29.37,
  measuredOn: "2026-10-14",
  source: "Adherence gate report /engines/_reports/int8-base-20261014-131525 (docs/int8-prompt-adherence.md)",
} as const;

export const speedup = (facts = INT8_VS_FP16) => facts.fp16Ms / facts.int8Ms;
