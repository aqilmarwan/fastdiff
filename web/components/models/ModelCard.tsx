import Link from "next/link";

import { FOCUS_RING, surfaceClass } from "@/components/ui";
import type { InferenceVariant } from "@/lib/api/inference";
import { servable, typicalSeconds } from "@/lib/models";
import { precisionOf } from "@/lib/precision";

/**
 * One engine in the gallery.
 *
 * Artwork on top, identifier, description, then tags -- the shape a model
 * gallery has settled on, because the picture is what you scan and the text is
 * what you confirm with. The whole card is the link rather than a button in the
 * corner: on a grid of tiles a small target inside a large tile is a worse
 * click for everyone and a much worse one on a phone.
 *
 * The art is Atkinson-dithered semiconductor photography, one distinct plate
 * per variant, inked in that variant's precision colour. See scripts/dither.py
 * for why Atkinson rather than Floyd-Steinberg, and for the sources.
 *
 * Square corners throughout -- tile, tags and chip. A 1-bit dither is built out
 * of hard square dots, and rounding the frame around it fought the artwork it
 * was holding. `rounded-none` is an override, not a default: `.surface` carries
 * a 0.75rem radius for the console's panels, and utilities beat `@layer
 * components`, which is checked against the rendered page rather than assumed.
 *
 * Framed on the marketing site as well as in the console, which looks like a
 * break from the borderless rule in components/ui/layout.tsx. It is not: that
 * rule says the site separates *prose* by whitespace and that frames there were
 * decoration. A tile in a gallery is not prose.
 */

/** Precision-keyed accents, written out. Tailwind scans for whole class names,
 *  so `text-${precision}` compiles to nothing at all -- no error, no warning,
 *  just an uncoloured chip. tests/design-system.test.ts guards this. */
const CHIP: Record<string, string> = {
  fp16: "border-fp16/30 bg-fp16/10 text-fp16",
  int8: "border-int8/30 bg-int8/10 text-int8",
  fp8: "border-fp8/30 bg-fp8/10 text-fp8",
};
const RULE: Record<string, string> = {
  fp16: "border-t-fp16",
  int8: "border-t-int8",
  fp8: "border-t-fp8",
};

function Tag({ children }: { children: React.ReactNode }) {
  return (
    <span className="border border-line px-1.5 py-0.5 font-mono text-[11px] text-faint">
      {children}
    </span>
  );
}

export function ModelCard({
  variant,
  href,
  showAvailability = false,
}: {
  variant: InferenceVariant;
  href: string;
  /**
   * Dim the tile when the engine bundle is not on the serving volume. The
   * console turns this on -- it is a tool, and choosing a cold engine wastes a
   * real request. The public gallery leaves it off: which engines happen to be
   * warm is an operational detail, not something a shop window should report.
   */
  showAvailability?: boolean;
}) {
  const precision = precisionOf(variant.id) ?? "fp16";
  const ready = !showAvailability || servable(variant);

  return (
    <Link
      href={href}
      className={`${surfaceClass(
        `group flex flex-col overflow-hidden rounded-none border-t-2 transition hover:border-line-strong ${RULE[precision]}`,
      )} ${FOCUS_RING} ${ready ? "" : "opacity-55"}`}
    >
      {/* Decorative: the identifier and description below carry the meaning,
          so announcing "dithered photograph of a cleanroom" would only add
          noise between the tiles. */}
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        src={`/models/${variant.id}.png`}
        alt=""
        width={640}
        height={400}
        // The dot pattern is the design. Without this the browser resamples it
        // into grey mush on any high-density display.
        style={{ imageRendering: "pixelated" }}
        className="aspect-[16/10] w-full bg-ink-2 object-cover"
      />

      <div className="flex flex-1 flex-col p-4">
        <p className="truncate text-sm">
          <span className="text-faint">fastdiff/</span>
          <span className="font-medium text-fg">{variant.id}</span>
        </p>

        <p className="mt-2 line-clamp-2 text-xs leading-relaxed text-muted">{variant.blurb}</p>

        {/* The numbers live as tags rather than a metric grid: at tile width a
            three-column grid of labelled figures collides, and these are for
            comparing across cards, not reading in depth. */}
        <div className="mt-3 flex flex-wrap gap-1">
          <Tag>{variant.stepsPerSec.toFixed(1)} steps/s</Tag>
          <Tag>{variant.vramGB.toFixed(1)} GB</Tag>
          <Tag>q{variant.quality}</Tag>
          <Tag>~{typicalSeconds(variant).toFixed(1)}s</Tag>
        </div>

        <div className="mt-auto flex flex-wrap items-center gap-2 pt-3">
          <span
            className={`border px-1.5 py-0.5 font-mono text-[11px] ${CHIP[precision]}`}
          >
            {variant.precision.toLowerCase()} · text-to-image
          </span>
          {!ready ? <span className="font-mono text-[11px] text-faint">not loaded</span> : null}
        </div>
      </div>
    </Link>
  );
}
