/**
 * An icon's original: the real source image a Reimagined shot was rebuilt from
 * (docs/frontend-rebuild-prompt.md, 18.15). Letterboxed into whatever frame it
 * sits in -- an artwork is never cropped -- and labelled as not ours wherever
 * it appears: the label is part of this component, so no page can show an
 * original without it.
 *
 * Server-safe, like Poster: no hooks.
 */

import { mediaUrl, type Original, type Rendition } from "@/lib/media";

type Props = {
  original: Original;
  sizes: string;
  /** Where the "Original" label sits; off when the caller shows one beside the frame. */
  label?: "top-left" | "bottom-left" | false;
  className?: string;
};

const srcSet = (renditions: Rendition[]) =>
  [...renditions]
    .sort((a, b) => a.width - b.width)
    .map((rendition) => `${mediaUrl(rendition.path)} ${rendition.width}w`)
    .join(", ");

/** "Original · public domain" or "Original · CC0": what the label says. */
export const originalLabel = (original: Original) => `Original · ${original.license === "CC0" ? "CC0" : "public domain"}`;

export function OriginalPoster({ original, sizes, label = "bottom-left", className = "" }: Props) {
  const avif = original.posters.filter((poster) => poster.format === "avif");
  const fallback = original.posters.filter((poster) => poster.format !== "avif");
  const largest = [...original.posters].sort((a, b) => b.width - a.width)[0];
  const src = [...(fallback.length ? fallback : avif)].sort((a, b) => b.width - a.width)[0];

  return (
    <div className={`relative size-full bg-panel ${className}`}>
      <picture>
        {avif.length > 0 && fallback.length > 0 ? <source type="image/avif" srcSet={srcSet(avif)} sizes={sizes} /> : null}
        <img
          src={mediaUrl(src.path)}
          srcSet={srcSet(fallback.length ? fallback : avif)}
          sizes={sizes}
          width={largest.width}
          height={largest.height}
          alt={`The original: ${original.work}`}
          loading="lazy"
          decoding="async"
          className="size-full object-contain"
        />
      </picture>
      {label ? (
        <span
          className={`pointer-events-none absolute left-2 bg-ink/85 px-1.5 py-0.5 text-xs text-fg ${label === "top-left" ? "top-2" : "bottom-2"}`}
        >
          {originalLabel(original)}
        </span>
      ) : null}
    </div>
  );
}
