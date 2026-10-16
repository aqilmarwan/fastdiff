/**
 * A media item's still: the poster every piece of media starts as, and the
 * whole design when motion is off (docs/frontend-rebuild-prompt.md, 17.1).
 *
 * A responsive <picture>: AVIF first, WebP for browsers without it, sized by
 * the manifest so the box never shifts when the file lands. Served straight
 * from the media origin -- the files are already the sizes we need, so they
 * skip Vercel's image optimiser (17.9).
 *
 * Server-safe: no hooks, usable from server and client components alike.
 */

import { mediaUrl, type MediaItem, type Rendition } from "@/lib/media";

type Props = {
  item: MediaItem;
  /** The `sizes` attribute: how wide this renders at each breakpoint. */
  sizes: string;
  alt?: string;
  /** The stage's poster is the LCP element: fetched first, never lazily. */
  priority?: boolean;
  className?: string;
};

const srcSet = (renditions: Rendition[]) =>
  renditions
    .sort((a, b) => a.width - b.width)
    .map((rendition) => `${mediaUrl(rendition.path)} ${rendition.width}w`)
    .join(", ");

export function Poster({ item, sizes, alt = "", priority = false, className = "" }: Props) {
  const avif = item.posters.filter((poster) => poster.format === "avif");
  const fallback = item.posters.filter((poster) => poster.format !== "avif");
  const largest = [...item.posters].sort((a, b) => b.width - a.width)[0];
  const src = [...(fallback.length ? fallback : avif)].sort((a, b) => b.width - a.width)[0];

  return (
    <picture>
      {avif.length > 0 && fallback.length > 0 ? <source type="image/avif" srcSet={srcSet(avif)} sizes={sizes} /> : null}
      <img
        src={mediaUrl(src.path)}
        srcSet={srcSet(fallback.length ? fallback : avif)}
        sizes={sizes}
        width={largest.width}
        height={largest.height}
        alt={alt}
        loading={priority ? "eager" : "lazy"}
        fetchPriority={priority ? "high" : "auto"}
        decoding="async"
        className={`size-full object-cover ${className}`}
      />
    </picture>
  );
}
