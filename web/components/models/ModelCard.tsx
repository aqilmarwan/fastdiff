import type { ReactNode } from "react";

import { Metric, PrecisionBadge, Surface } from "@/components/ui";
import type { InferenceVariant } from "@/lib/api/inference";
import { servable } from "@/lib/models";
import { precisionOf } from "@/lib/precision";

/**
 * One engine, on both sides of the app.
 *
 * This is framed, on the marketing site as well as in the console, which looks
 * like a break from the borderless rule in components/ui/layout.tsx. It is not.
 * That rule says the site separates *prose* by whitespace and that frames on it
 * were decoration; the reason the console gets edges is that dense data needs
 * them. Three metrics, a spec line and a licence is dense data wherever it is
 * rendered, so it earns the same treatment on either surface.
 *
 * `action` comes from the caller because the next step differs: the console can
 * open the playground directly, while the public site has to go through sign-in
 * first. The card should not know which surface it is on.
 */

/**
 * The coloured left rule, keyed off precision.
 *
 * Complete literal strings. Tailwind scans source for whole class names, so
 * `border-l-${precision}` compiles to nothing at all -- no error, no warning,
 * just an uncoloured card. tests/design-system.test.ts guards this.
 */
const RULE: Record<string, string> = {
  fp16: "border-l-fp16",
  int8: "border-l-int8",
  fp8: "border-l-fp8",
};

export function ModelCard({
  variant,
  action,
}: {
  variant: InferenceVariant;
  action?: ReactNode;
}) {
  const precision = precisionOf(variant.id);
  const ready = servable(variant);
  const rule = precision ? RULE[precision] : "border-l-line-strong";

  return (
    <Surface
      as="article"
      className={`flex flex-col border-l-2 p-5 ${rule} ${ready ? "" : "opacity-60"}`}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-base text-fg">{variant.label}</h3>
          <p className="mt-0.5 font-mono text-xs text-faint">{variant.id}</p>
        </div>
        <PrecisionBadge precision={variant.precision} />
      </div>

      <p className="mt-3 text-sm leading-relaxed text-muted">{variant.blurb}</p>

      {/* The three numbers you actually choose on. Everything else is detail. */}
      <dl className="mt-5 grid grid-cols-3 gap-4">
        <Metric label="Throughput" value={`${variant.stepsPerSec.toFixed(1)}/s`} />
        <Metric label="Peak VRAM" value={`${variant.vramGB.toFixed(1)} GB`} />
        <Metric label="Quality" value={`${variant.quality}`} />
      </dl>

      <p className="mt-5 text-xs leading-relaxed text-faint">
        {variant.base} · {variant.sizeGB.toFixed(1)} GB on disk · {variant.defaultSteps} steps
        by default · {variant.licence}
      </p>

      {/* mt-auto pins the action to the bottom, so cards with blurbs of
          different lengths still line their buttons up across the grid. */}
      <div className="mt-auto pt-5">
        {ready ? (
          action
        ) : (
          <p className="text-xs text-faint">
            Engine bundle not on the serving volume yet, so this variant cannot run.
          </p>
        )}
      </div>
    </Surface>
  );
}
