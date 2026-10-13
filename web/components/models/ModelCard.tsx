import Link from "next/link";

import { FOCUS_RING, surfaceClass } from "@/components/ui";
import { isBenchmarked, servable, typicalSeconds, type GalleryModel } from "@/lib/models";
import { precisionOf } from "@/lib/precision";
import { BRAND } from "@/lib/brand";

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
 * per model, inked in that model's precision colour. See scripts/dither.py for
 * why Atkinson rather than Floyd-Steinberg, and for the sources.
 *
 * Square corners throughout -- tile, tags and chip. A 1-bit dither is built out
 * of hard square dots, and rounding the frame around it fought the artwork it
 * was holding. `rounded-none` is an override, not a default: `.surface` carries
 * a 0.75rem radius for the console's panels, and utilities beat `@layer
 * components`, which is checked against the rendered page rather than assumed.
 *
 * Announced models render without tags. They have no engine, so they have no
 * benchmark, and a card that filled those slots with plausible-looking figures
 * would be publishing a measurement nobody took. They also drop the precision
 * colour: the accent is reserved for things that actually run, so "announced"
 * reads as a different kind of thing at a glance rather than a caption you have
 * to notice.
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
  bf16: "border-bf16/30 bg-bf16/10 text-bf16",
  fp16: "border-fp16/30 bg-fp16/10 text-fp16",
  int8: "border-int8/30 bg-int8/10 text-int8",
  fp8: "border-fp8/30 bg-fp8/10 text-fp8",
};
const RULE: Record<string, string> = {
  bf16: "border-t-bf16",
  fp16: "border-t-fp16",
  int8: "border-t-int8",
  fp8: "border-t-fp8",
};
const NEUTRAL_CHIP = "border-line-strong bg-panel-2 text-muted";
const NEUTRAL_RULE = "border-t-line-strong";

function Tag({ children }: { children: React.ReactNode }) {
  return (
    <span className="border border-line px-1.5 py-0.5 font-mono text-[11px] text-faint">
      {children}
    </span>
  );
}

export function ModelCard({
  model,
  href,
  showAvailability = false,
}: {
  model: GalleryModel;
  href: string;
  /**
   * Dim the tile when a served engine's bundle is not on the volume. The
   * console turns this on -- it is a tool, and choosing a cold engine wastes a
   * real request. The public gallery leaves it off: which engines happen to be
   * warm is an operational detail, not something a shop window should report.
   */
  showAvailability?: boolean;
}) {
  const announced = model.status === "announced";
  const precision = precisionOf(model.id) ?? "fp16";
  const ready = announced || !showAvailability || servable(model);

  const rule = announced ? NEUTRAL_RULE : RULE[precision];
  const chip = announced ? NEUTRAL_CHIP : CHIP[precision];

  return (
    <Link
      href={href}
      className={`${surfaceClass(
        `group flex flex-col overflow-hidden rounded-none border-t-2 transition hover:border-line-strong ${rule}`,
      )} ${FOCUS_RING} ${ready ? "" : "opacity-55"}`}
    >
      {/* Decorative: the identifier and description below carry the meaning,
          so announcing "dithered photograph of a cleanroom" would only add
          noise between the tiles. */}
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        src={`/models/${model.id}.png`}
        alt=""
        width={640}
        height={400}
        // The dot pattern is the design. Without this the browser resamples it
        // into grey mush on any high-density display.
        style={{ imageRendering: "pixelated" }}
        className={`aspect-[16/10] w-full bg-ink-2 object-cover ${announced ? "opacity-70" : ""}`}
      />

      <div className="flex flex-1 flex-col p-4">
        <p className="truncate text-sm">
          <span className="text-faint">{`${BRAND.name}/`}</span>
          <span className="font-medium text-fg">{model.displayId}</span>
        </p>

        <p className="mt-2 line-clamp-2 text-xs leading-relaxed text-muted">{model.blurb}</p>

        {/* Tags only where there is something measured to put in them. At tile
            width a three-column grid of labelled figures collides, and these
            numbers are for comparing across cards, not reading in depth. */}
        <div className="mt-3 flex flex-wrap gap-1">
          {isBenchmarked(model.metrics) && model.metrics ? (
            <>
              <Tag>{model.metrics.stepsPerSec.toFixed(1)} steps/s</Tag>
              <Tag>{model.metrics.vramGB.toFixed(1)} GB</Tag>
              {model.metrics.quality > 0 ? <Tag>q{model.metrics.quality}</Tag> : null}
              <Tag>~{typicalSeconds(model.metrics).toFixed(1)}s</Tag>
            </>
          ) : (
            <Tag>not benchmarked yet</Tag>
          )}
        </div>

        <div className="mt-auto flex flex-wrap items-center gap-2 pt-3">
          <span className={`border px-1.5 py-0.5 font-mono text-[11px] ${chip}`}>
            text-to-image
          </span>
          {announced ? (
            <span className="font-mono text-[11px] text-faint">coming soon</span>
          ) : !ready ? (
            <span className="font-mono text-[11px] text-faint">not loaded</span>
          ) : null}
        </div>
      </div>
    </Link>
  );
}
