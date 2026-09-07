import type { ReactNode } from "react";

import { Metric, PrecisionBadge, Surface } from "@/components/ui";
import type { InferenceVariant } from "@/lib/api/inference";
import { previewFor, servable, typicalSeconds } from "@/lib/models";
import { precisionOf } from "@/lib/precision";

/**
 * One engine, on both sides of the app.
 *
 * Image-led: a sample render carries more than any spec line, and every preview
 * is the same prompt at the same seed, so the row of cards is itself the
 * argument -- these engines differ only in precision, and you can see what that
 * costs. The metrics stay, because "looks fine and is 1.6x faster" is the whole
 * pitch and half of it is numbers.
 *
 * Framed on the marketing site as well as in the console, which looks like a
 * break from the borderless rule in components/ui/layout.tsx. It is not: that
 * rule says the site separates *prose* by whitespace and that frames there were
 * decoration. The console gets edges because dense data needs them, and an
 * image plus three metrics plus a spec line is dense data on either surface.
 *
 * `action` is a prop because the next step differs -- the console opens the
 * playground directly, the public site has to go through sign-in first. The
 * card should not know which surface it is on.
 */

/**
 * Precision-keyed accents, as complete literal strings. Tailwind scans source
 * for whole class names, so `border-l-${precision}` compiles to nothing at all
 * -- no error, no warning, just an uncoloured card. The test in
 * tests/design-system.test.ts guards this.
 */
const RULE: Record<string, string> = {
  fp16: "border-l-fp16",
  int8: "border-l-int8",
  fp8: "border-l-fp8",
};
const WASH: Record<string, string> = {
  fp16: "bg-fp16/5",
  int8: "bg-int8/5",
  fp8: "bg-fp8/5",
};

function Chip({ children }: { children: ReactNode }) {
  return (
    <span className="rounded-md border border-line px-2 py-1 font-mono text-xs text-muted">
      {children}
    </span>
  );
}

export function ModelCard({
  variant,
  action,
  showAvailability = false,
}: {
  variant: InferenceVariant;
  action?: ReactNode;
  /**
   * Dim the card and replace its action when the engine bundle is not on the
   * serving volume. The console turns this on -- it is a tool, and picking an
   * engine that cannot run wastes a real request. The public site leaves it
   * off: which engines happen to be warm is an operational detail, and a shop
   * window should not read as a status board.
   */
  showAvailability?: boolean;
}) {
  const precision = precisionOf(variant.id);
  const ready = !showAvailability || servable(variant);
  const preview = previewFor(variant.id);
  const rule = precision ? RULE[precision] : "border-l-line-strong";
  const wash = precision ? WASH[precision] : "bg-panel-2";

  return (
    <Surface
      as="article"
      className={`flex flex-col overflow-hidden border-l-2 ${rule} ${ready ? "" : "opacity-60"}`}
    >
      <div className="flex flex-col gap-5 p-5 sm:flex-row">
        {preview ? (
          /* A static asset committed alongside the code, not a generated data
             URL, so it is cacheable and costs the GPU nothing to serve. */
          // eslint-disable-next-line @next/next/no-img-element
          <img
            src={preview}
            alt={`Sample render from ${variant.label}`}
            width={176}
            height={176}
            className="aspect-square w-full shrink-0 rounded-lg border border-line object-cover sm:w-44"
          />
        ) : (
          /* No sample committed yet. A tinted panel rather than a broken image
             or a grey box: it holds the layout and still reads as deliberate. */
          <div
            aria-hidden
            className={`grid aspect-square w-full shrink-0 place-items-center rounded-lg border border-line sm:w-44 ${wash}`}
          >
            <span className="font-mono text-xs text-faint">no sample yet</span>
          </div>
        )}

        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="min-w-0">
              <h3 className="text-base text-fg">{variant.label}</h3>
              <p className="mt-0.5 truncate font-mono text-xs text-faint">{variant.id}</p>
            </div>
            <PrecisionBadge precision={variant.precision} />
          </div>

          <p className="mt-3 text-sm leading-relaxed text-muted">{variant.blurb}</p>
        </div>
      </div>

      {/* The three numbers you actually choose on, at full card width.
          Beside the image they had about 264px on the landing page's narrower
          grid, which is not enough for three labels: "PEAK VRAM" wrapped and
          ran into "THROUGHPUT". Full width costs a little height and removes a
          collision that only appeared at one breakpoint on one of the two
          surfaces -- exactly the kind that survives review. */}
      <dl className="grid grid-cols-3 gap-4 px-5 pb-5">
        <Metric label="Throughput" value={`${variant.stepsPerSec.toFixed(1)}/s`} />
        <Metric label="Peak VRAM" value={`${variant.vramGB.toFixed(1)} GB`} />
        <Metric label="Quality" value={`${variant.quality}`} />
      </dl>

      {/* Meta on the left, the way out on the right. */}
      <div className="mt-auto flex flex-wrap items-center justify-between gap-3 border-t border-line px-5 py-3">
        {/* The licence rides here rather than in a spec line under the blurb.
            It is the one detail nobody should have to dig for on a model
            catalogue, and a chip keeps it without adding another paragraph. */}
        <div className="flex flex-wrap gap-1.5">
          <Chip>Text to Image</Chip>
          <Chip>1024²</Chip>
          <Chip>~{typicalSeconds(variant).toFixed(1)}s</Chip>
          <Chip>{variant.licence}</Chip>
        </div>
        {ready ? (
          action
        ) : (
          <p className="text-xs text-faint">Engine bundle not on the serving volume</p>
        )}
      </div>
    </Surface>
  );
}
